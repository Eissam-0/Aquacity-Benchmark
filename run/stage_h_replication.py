# -*- coding: utf-8 -*-
"""Stage H: compare the results across every finished realisation.

Nothing that is already saved is trained again. The script adds:
  * the error of every model on every test event, so the uncertainty can be
    resampled by event instead of by overlapping window
  * how stable the ranking is: mean rank, spread, how often each model wins and
    how often it beats persistence
  * the Spearman rank correlation between each pair of realisations
  * a split of the log squared error into model, realisation and interaction
    parts, with events as replicates
  * transfer: models trained on one realisation tested on the held-out events of
    every other one, with no retraining

    python stage_h_replication.py 0 1 2      -> results/replication.json   (realisations 0 to 2 only)
    python stage_h_replication.py            -> results/replication_0_1_..._9.json   (every finished one)
"""
import os, sys, json, glob, time  # standard library
import numpy as np
import torch, torch.nn as nn                        # the saved networks
from scipy import stats as sstats                   # Spearman and Pearson correlations
from sklearn.ensemble import RandomForestRegressor  # tree baselines are refitted here
import xgboost as xgb, lightgbm as lgb

sys.stdout.reconfigure(encoding="utf-8")  # utf-8 output on any console
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script
WIN, HOR, SPH = 30, 24, [1, 6, 24]  # same window, horizon and lead times as stage B
NJ = 4  # threads for random forest and LightGBM (their results do not depend on it)
T0 = time.time()  # start time


def log(m):  # print a message with the time since the start
    print("[%6.1fs] %s" % (time.time() - T0, m), flush=True)


def dirs(r):  # data and results folders of realisation r
    return (os.path.join(HERE, "data" if r == 0 else "data_r%d" % r),
            os.path.join(HERE, "results" if r == 0 else "results_r%d" % r))


def finished(r):
    """A model run is finished only when its results file holds the main table and a runtime;
    stage_b checkpoints partial results to the same file while it is still running."""
    p = os.path.join(dirs(r)[1], "stage_b.json")
    # the cache, the networks and the results must all exist
    if not (os.path.exists(p) and os.path.exists(os.path.join(dirs(r)[1], "datasets.npz"))
            and os.path.exists(os.path.join(dirs(r)[1], "train_ckpt.pt"))):
        return False
    try:
        B = json.load(open(p))
    except ValueError:
        return False
    return "main" in B and "runtime_s" in B


torch.set_num_threads(4)          # share the machine with any generation run in progress
REALS = sorted(r for r in range(0, 64) if finished(r))  # realisations with a finished stage B
log("realisations found: %s" % REALS)


# ----------------------------------------------------------------- models
# the classes below are copied from stage_b_models.py so the saved weights load as
# they are; importing that module would rerun the whole study
import math
import torch.nn.functional as F


class PosEnc(nn.Module):  # same as in stage B
    def __init__(s, d, mx=64):
        super().__init__(); pe = torch.zeros(mx, d)
        pos = torch.arange(mx).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        s.register_buffer("pe", pe.unsqueeze(0))

    def forward(s, x):
        return x + s.pe[:, :x.size(1)]


class AttNet(nn.Module):  # same as in stage B
    def __init__(s, f=9, d=64, nh=4, nl=3, hor=HOR, dr=0.2):
        super().__init__(); s.emb = nn.Linear(f, d); s.pe = PosEnc(d)
        L = nn.TransformerEncoderLayer(d, nh, 4 * d, dropout=dr, batch_first=True, activation="gelu")
        s.enc = nn.TransformerEncoder(L, nl)
        s.head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(dr), nn.Linear(128, hor))

    def forward(s, x):
        return F.softplus(s.head(s.enc(s.pe(s.emb(x)))[:, -1]))


class RNNNet(nn.Module):  # same as in stage B
    def __init__(s, kind="lstm", f=9, h=64, nl=2, hor=HOR):
        super().__init__()
        s.rnn = (nn.LSTM if kind == "lstm" else nn.GRU)(f, h, nl, batch_first=True, dropout=0.1)
        s.head = nn.Linear(h, hor)

    def forward(s, x):
        return F.softplus(s.head(s.rnn(x)[0][:, -1]))


def flat(X):  # same flat rows as in stage B
    r = X[:, :, 1]; s = X[:, :, 5]; q = X[:, :, 8]
    return np.column_stack([X[:, -1, :], r.sum(1), r.max(1), r[:, -6:].sum(1), r[:, -12:].sum(1),
                            s.max(1), X[:, :, 0].mean(1), X[:, :, 2].max(1), X[:, :, 3].min(1),
                            q.max(1), q[:, -6:].mean(1)])


def nets_of(r):
    """Load the checkpointed sequence models of realisation r, with its own scaler."""
    _, res = dirs(r)
    ck = torch.load(os.path.join(res, "train_ckpt.pt"), weights_only=False)  # saved networks and settings
    ga = ck.get("cfg_att") or dict(d=64, nh=4, nl=3, dr=0.2)  # settings picked by the search, or the defaults
    gl = ck.get("cfg_lstm") or dict(h=64, nl=2)
    gg = ck.get("cfg_gru") or dict(h=64, nl=2)
    att = AttNet(d=ga["d"], nh=ga["nh"], nl=ga["nl"], dr=ga["dr"]); att.load_state_dict(ck["att"])
    lstm = RNNNet("lstm", h=gl["h"], nl=gl["nl"]); lstm.load_state_dict(ck["lstm"])
    gru = RNNNet("gru", h=gg["h"], nl=gg["nl"]); gru.load_state_dict(ck["gru"])
    for m in (att, lstm, gru):  # prediction mode
        m.eval()
    return att, lstm, gru


def forward(model, X, mu, sd, mc=0):  # prediction in batches of 512; mc > 0 averages mc dropout passes
    out, out2 = [], []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            # standardise with the given scaler
            xb = torch.tensor(((X[i:i + 512] - mu) / sd).astype(np.float32))
            if mc:
                model.train()  # dropout on
                P = np.stack([model(xb).numpy() for _ in range(mc)])
                out.append(P.mean(0)); out2.append(P.std(0)); model.eval()
            else:
                out.append(model(xb).numpy())
    return np.concatenate(out), (np.concatenate(out2) if mc else None)


def trees_of(Ftr, Ytr):  # refit the three tree baselines on realisation r
    # 300 trees, depth up to 14
    rf = RandomForestRegressor(n_estimators=300, max_depth=14, n_jobs=NJ, random_state=0).fit(Ftr, Ytr)
    # XGBoost's multi-output fit only repeats exactly for a fixed thread count
    # (check_xgb_repeatability.py: 4, 8 and 16 threads give PSS 0.329, 0.343 and 0.365 on
    # realisation 0). The study ran it on 16 threads, so the refit does too.
    xg = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, n_jobs=16, random_state=0,
                          multi_strategy="multi_output_tree").fit(Ftr, Ytr)
    # LightGBM: one model per lead time
    lgbms = [lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, n_jobs=NJ,
                               random_state=0, verbose=-1).fit(Ftr, Ytr[:, k]) for k in range(HOR)]
    return rf, xg, lgbms


def tree_predict(models, F):  # forecasts of the three tree models
    rf, xg, lgbms = models
    return {"Random Forest": rf.predict(F), "XGBoost": xg.predict(F),
            "LightGBM": np.column_stack([m.predict(F) for m in lgbms])}


# ----------------------------------------------------------------- per realisation
def load(r):  # datasets and saved outputs of realisation r
    data, res = dirs(r)
    c = np.load(os.path.join(res, "datasets.npz"))  # datasets cached by stage B
    d = dict(Xtr=c["Xtr"], Ytr=c["Ytr"], Xte=c["Xte"], Yte=c["Yte"], Mte=c["Mte"])  # train and test sets
    d["mu"] = d["Xtr"].reshape(-1, d["Xtr"].shape[-1]).mean(0)  # input mean, as in stage B
    d["sd"] = d["Xtr"].reshape(-1, d["Xtr"].shape[-1]).std(0) + 1e-6  # input spread
    d["Ftr"], d["Fte"] = flat(d["Xtr"]), flat(d["Xte"])  # flat rows for the trees
    fp = os.path.join(res, "fusion_feats.npz")  # fusion inputs, if saved
    d["feat"] = np.load(fp) if os.path.exists(fp) else None
    pp = os.path.join(res, "preds.npz")  # saved forecasts, if any
    d["preds"] = np.load(pp) if os.path.exists(pp) else None
    return d


def predictions(r, D, models):
    """Every model's prediction on realisation r's own test set."""
    att, lstm, gru = models["nets"]
    P = {}  # forecasts by model name
    # the attention forecast is a Monte Carlo mean; use the exact passes the study used
    if D["preds"] is not None and "att_mean" in D["preds"]:
        P["Attention (ours, temporal)"] = D["preds"]["att_mean"]
    else:
        torch.manual_seed(0)  # fixed seed for the dropout passes
        P["Attention (ours, temporal)"] = forward(att, D["Xte"], D["mu"], D["sd"], mc=40)[0]
    P["LSTM"] = forward(lstm, D["Xte"], D["mu"], D["sd"])[0]
    P["GRU"] = forward(gru, D["Xte"], D["mu"], D["sd"])[0]
    P.update(tree_predict(models["trees"], D["Fte"]))  # tree models
    P["Persistence"] = np.repeat(D["Mte"][:, 2:3], HOR, axis=1)  # persistence
    P["Climatology"] = np.tile(D["Ytr"].mean(0), (len(D["Yte"]), 1))  # climatology
    if D["feat"] is not None:
        sp = D["feat"]["SP_te"]                    # spatial network peaks at 1, 6 and 24 h
        P["Spatial PINN only"] = np.column_stack(  # interpolated to the 24 lead times
            [np.interp(np.arange(1, HOR + 1), np.array(SPH, float), sp[i]) for i in range(len(sp))]).T
    if D["preds"] is not None and "fusion" in D["preds"]:
        P["Three-network fusion (ours)"] = D["preds"]["fusion"]
    return {k: np.clip(v, 0, None) for k, v in P.items()}  # no negative depths


def per_event(P, Y, ev):
    """Mean squared error per model per event."""
    out = {}
    for k, p in P.items():
        out[k] = {int(e): float(np.mean((Y[ev == e] - p[ev == e]) ** 2)) for e in np.unique(ev)}
    return out


REAL_DATA, PER_EVENT, PSS, REFIT_GAP = {}, {}, {}, {}   # results per realisation
SELECT = [int(a) for a in sys.argv[1:] if a.isdigit()]  # realisations named on the command line, if any
if SELECT:
    REALS = [r for r in REALS if r in SELECT]
    log("restricted to realisations %s" % REALS)
for r in REALS:  # each realisation
    D = load(r)  # its data
    log("r%d: fitting tree baselines on %d training windows" % (r, len(D["Ftr"])))
    models = dict(nets=nets_of(r), trees=trees_of(D["Ftr"], D["Ytr"]))  # saved networks, refitted trees
    P = predictions(r, D, models)  # test forecasts
    ev = D["Mte"][:, 0].astype(int)  # event id of each test window
    PER_EVENT[r] = per_event(P, D["Yte"], ev)  # error per model per event
    mse = {k: float(np.mean((D["Yte"] - p) ** 2)) for k, p in P.items()}  # MSE of the refit
    refit = {k: 1 - mse[k] / mse["Persistence"] for k in mse}  # skill of the refit against persistence
    # the skill used in the paper comes from the stage B run that made the other tables;
    # the refit only gives the per event errors, and the gap between the two is saved
    Bc = json.load(open(os.path.join(dirs(r)[1], "stage_b.json")))["main"]  # main table of stage B
    pc = Bc["Persistence"]["RMSE"]  # persistence RMSE
    PSS[r] = {k: 1 - (Bc[k]["RMSE"] / pc) ** 2 for k in refit if k in Bc}  # persistence skill score per model
    REFIT_GAP[r] = {k: refit[k] - PSS[r][k] for k in PSS[r]}  # refit minus stage B
    REAL_DATA[r] = dict(D=D, models=models, n_events=len(np.unique(ev)), n_windows=len(ev))
    log("r%d: %d test events, %d windows; best model %s" %
        (r, REAL_DATA[r]["n_events"], len(ev), max(PSS[r], key=PSS[r].get)))

MODELS = [m for m in PSS[REALS[0]] if all(m in PSS[r] for r in REALS)]  # models present in every realisation

# ----------------------------------------------------------------- ranking stability
# rank of each model in each realisation, 1 = best
rank = {r: {m: i + 1 for i, m in enumerate(sorted(MODELS, key=lambda k: -PSS[r][k]))} for r in REALS}
stability = {}
for m in MODELS:                      # each model
    rk = [rank[r][m] for r in REALS]  # its rank in each realisation
    # skill and rank: mean, spread, range; share of wins, of top 3 places, of beating persistence
    stability[m] = dict(
        mean_pss=float(np.mean([PSS[r][m] for r in REALS])),
        sd_pss=float(np.std([PSS[r][m] for r in REALS], ddof=1)) if len(REALS) > 1 else 0.0,
        min_pss=float(np.min([PSS[r][m] for r in REALS])),
        max_pss=float(np.max([PSS[r][m] for r in REALS])),
        mean_rank=float(np.mean(rk)), sd_rank=float(np.std(rk, ddof=1)) if len(REALS) > 1 else 0.0,
        best_rank=int(np.min(rk)), worst_rank=int(np.max(rk)),
        top1_frac=float(np.mean([x == 1 for x in rk])),
        top3_frac=float(np.mean([x <= 3 for x in rk])),
        beats_persistence_frac=float(np.mean([PSS[r][m] > 0 for r in REALS])))

# Spearman rank correlation between every pair of realisations
corr = {}
for i, a in enumerate(REALS):
    for b in REALS[i + 1:]:  # each pair once
        # skill of every model in a and in b
        va = [PSS[a][m] for m in MODELS]; vb = [PSS[b][m] for m in MODELS]
        corr["%d-%d" % (a, b)] = float(sstats.spearmanr(va, vb).statistic)

# ----------------------------------------------------------------- variance decomposition
# log squared error per (model, realisation, event): sums of squares for the
# realisation, the model and their interaction, with events as replicates
def decompose(relative):
    """Variance components of per-event loss.

    relative=True analyses log(MSE_model / MSE_persistence) on the same event, which
    removes how hard the event is and leaves the differences between models; False
    analyses log MSE, where event difficulty dominates.
    """
    rows = []  # one row per (model, realisation, event)
    for r in REALS:
        for m in MODELS:
            if m == "Persistence":  # persistence is the baseline, so it is left out
                continue
            for e, v in PER_EVENT[r][m].items():
                # persistence error on the same event, or 1
                base = PER_EVENT[r]["Persistence"][e] if relative else 1.0
                rows.append((m, r, np.log(max(v, 1e-12) / max(base, 1e-12))))  # log of the error ratio
    mm = np.array([x[0] for x in rows]); rr = np.array([x[1] for x in rows])  # model and realisation labels
    yy = np.array([x[2] for x in rows]); gm = yy.mean()  # values and their grand mean
    ss_tot = float(((yy - gm) ** 2).sum())  # total sum of squares

    def ss(labels):  # sum of squares between the groups of a label
        return float(sum((labels == lv).sum() * (yy[labels == lv].mean() - gm) ** 2
                         for lv in np.unique(labels)))

    ss_r, ss_m = ss(rr), ss(mm)  # realisation and model
    ss_cells = ss(np.array(["%s|%s" % (a, b) for a, b in zip(mm, rr)]))  # each model x realisation cell
    ss_int = max(ss_cells - ss_r - ss_m, 0.0)  # interaction, never below 0
    # each part as a share of the total
    return {"realisation": ss_r / ss_tot, "model": ss_m / ss_tot,
            "model_x_realisation": ss_int / ss_tot,
            "residual_event_within_realisation": max(ss_tot - ss_cells, 0.0) / ss_tot}


# the same split on the absolute log MSE (persistence included)
rows = []
for r in REALS:
    for m in MODELS:
        for e, v in PER_EVENT[r][m].items():
            rows.append((m, r, e, np.log(max(v, 1e-12))))
mm = np.array([x[0] for x in rows]); rr = np.array([x[1] for x in rows]); yy = np.array([x[3] for x in rows])
gm = yy.mean()                          # grand mean
ss_tot = float(((yy - gm) ** 2).sum())  # total sum of squares


def ss_factor(labels):  # sum of squares between the groups of a label
    s = 0.0
    for lv in np.unique(labels):
        k = labels == lv
        s += k.sum() * (yy[k].mean() - gm) ** 2
    return float(s)


ss_r = ss_factor(rr)                                         # realisation
ss_m = ss_factor(mm)                                         # model
cell = np.array(["%s|%s" % (a, b) for a, b in zip(mm, rr)])  # model x realisation cells
ss_cells = ss_factor(cell)
ss_int = max(ss_cells - ss_r - ss_m, 0.0)  # interaction
ss_res = max(ss_tot - ss_cells, 0.0)       # what is left: events within a cell
# both splits, as shares of the total
variance = {"absolute_log_mse": {"realisation": ss_r / ss_tot, "model": ss_m / ss_tot,
                                 "model_x_realisation": ss_int / ss_tot,
                                 "residual_event_within_realisation": ss_res / ss_tot},
            "relative_to_persistence": decompose(relative=True),
            "note": ("share of the total sum of squares, events as replicates. The relative "
                     "decomposition uses log(MSE_model / MSE_persistence) on the same event, which "
                     "removes event difficulty; persistence itself is excluded from it.")}

# ----------------------------------------------------------------- event-level bootstrap
rng = np.random.default_rng(0)  # fixed seed
boot = {}
for r in REALS:                                        # each realisation
    ev = sorted(PER_EVENT[r]["Persistence"])           # its test events
    B = 2000                                           # 2000 resamples
    idx = rng.integers(0, len(ev), size=(B, len(ev)))  # resample events with replacement
    out = {}
    for m in MODELS:
        num = np.array([PER_EVENT[r][m][e] for e in ev])  # model error per event
        den = np.array([PER_EVENT[r]["Persistence"][e] for e in ev])  # persistence error per event
        s = 1 - num[idx].mean(1) / den[idx].mean(1)  # skill on each resample
        out[m] = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]  # 95% interval
    boot[r] = out

# ----------------------------------------------------------------- cross-realisation transfer
transfer = {}
for src in REALS:  # train on src
    Ds, Ms = REAL_DATA[src]["D"], REAL_DATA[src]["models"]
    for tgt in REALS:  # test on every other realisation
        if tgt == src:
            continue
        Dt = REAL_DATA[tgt]["D"]     # target realisation
        att, lstm, gru = Ms["nets"]  # networks of the source
        # inputs scaled with the source's scaler, as the model saw them in training
        P = {"Attention (ours, temporal)": forward(att, Dt["Xte"], Ds["mu"], Ds["sd"])[0],
             "LSTM": forward(lstm, Dt["Xte"], Ds["mu"], Ds["sd"])[0],
             "GRU": forward(gru, Dt["Xte"], Ds["mu"], Ds["sd"])[0]}
        P.update(tree_predict(Ms["trees"], Dt["Fte"]))  # trees of the source
        P = {k: np.clip(v, 0, None) for k, v in P.items()}
        pers = np.repeat(Dt["Mte"][:, 2:3], HOR, axis=1)  # persistence on the target
        mp = float(np.mean((Dt["Yte"] - pers) ** 2))      # its MSE
        transfer["%d->%d" % (src, tgt)] = {k: 1 - float(np.mean((Dt["Yte"] - v) ** 2)) / mp for k, v in P.items()}
    log("transfer from r%d done" % src)

# does extrapolation demand also explain transfer? share of target test values above
# the source training maximum, against the transferred skill of each model family
TREES = {"Random Forest", "XGBoost", "LightGBM"}  # tree ensembles
demand, fam_skill = {}, {"trees": [], "networks": [], "all": []}
for k, v in transfer.items():  # each source -> target pair
    s, tg = map(int, k.split("->"))
    # share above the source training maximum
    demand[k] = float(np.mean(REAL_DATA[tg]["D"]["Yte"] > REAL_DATA[s]["D"]["Ytr"].max()))
    fam_skill["trees"].append(float(np.mean([x for m, x in v.items() if m in TREES])))
    fam_skill["networks"].append(float(np.mean([x for m, x in v.items() if m not in TREES])))
    fam_skill["all"].append(float(np.mean(list(v.values()))))
dem = [demand[k] for k in transfer]
# correlations need at least 3 pairs
transfer_demand = {"share_above_source_training_max": demand,
                   "corr": {f: float(sstats.pearsonr(dem, fam_skill[f]).statistic) for f in fam_skill}
                   if len(dem) > 2 else {},
                   "mean_by_source": {str(s): float(np.mean([np.mean(list(v.values())) for k, v in transfer.items()
                                                            if int(k.split("->")[0]) == s])) for s in REALS}}

# everything goes into one json file
OUT = dict(realisations=REALS, models=MODELS,
           n_events={str(r): REAL_DATA[r]["n_events"] for r in REALS},
           n_windows={str(r): REAL_DATA[r]["n_windows"] for r in REALS},
           pss={str(r): PSS[r] for r in REALS},
           ranks={str(r): rank[r] for r in REALS},
           stability=stability, spearman_between_realisations=corr,
           variance_decomposition=variance, event_bootstrap_pss_ci={str(r): boot[r] for r in REALS},
           transfer=transfer, transfer_demand=transfer_demand,
           refit_minus_canonical_pss={str(r): REFIT_GAP[r] for r in REALS})
# realisations 0 to 2 alone keep their own file; any other selection (all ten, say)
# is written alongside it, never over it
p = os.path.join(HERE, "results", "replication.json" if REALS == [0, 1, 2]
                 else "replication_%s.json" % "_".join(map(str, REALS)))
json.dump(OUT, open(p, "w"), indent=1)
log("wrote %s" % p)
# short summary in the log
log("mean rank: " + ", ".join("%s %.1f" % (m, stability[m]["mean_rank"])
                             for m in sorted(MODELS, key=lambda k: stability[k]["mean_rank"])))
for key in ("absolute_log_mse", "relative_to_persistence"):
    log("variance (%s): realisation %.1f%%, model %.1f%%, interaction %.1f%%, residual %.1f%%" %
        ((key,) + tuple(100 * variance[key][k] for k in
                        ("realisation", "model", "model_x_realisation",
                         "residual_event_within_realisation"))))
log("spearman between realisations: " + ", ".join("%s %.2f" % kv for kv in corr.items()))
tr = [v for k, v in transfer.items()]
log("transfer (mean PSS by model, source -> other realisations):")
for m in sorted(MODELS, key=lambda k: -np.mean([t.get(k, np.nan) for t in tr if k in t])):
    vals = [t[m] for t in tr if m in t]
    if vals:
        log("   %-30s within %+0.3f   transferred %+0.3f" %
            (m, np.mean([PSS[r][m] for r in REALS]), np.mean(vals)))
