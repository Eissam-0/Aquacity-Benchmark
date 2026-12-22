# -*- coding: utf-8 -*-
"""Statistics of the ten-realisation replication, shared by make_replication_figures.py and
make_schematics.py, so each number is computed in one place. Run it to print them.

Sources: run/results/replication_0_..._9.json (stage_h over every finished realisation),
run/results/extrapolation_all.json (stage_g all), and each realisation's stage_b.json,
stage_a_stats.json and flood_events.csv.
"""
import itertools, json, os
import numpy as np
import pandas as pd
from scipy import stats  # Wilcoxon test, Spearman correlation

TOOLS = os.path.dirname(os.path.abspath(__file__))  # this folder (plotting/)
ART = os.path.dirname(TOOLS)                        # repository root
RUN = os.path.join(ART, "run")                      # run/ folder
RES = os.path.join(RUN, "results")                  # results of realisation 0, where stages G and H write

# replication files from stage H
_rep = sorted(f for f in os.listdir(RES) if f.startswith("replication_0_") and f.endswith(".json"))
REP_FILE = os.path.join(RES, _rep[-1])  # the latest one
REP = json.load(open(REP_FILE))
X = json.load(open(os.path.join(RES, "extrapolation_all.json")))  # extrapolation results from stage G (all)
REALS = REP["realisations"]  # realisations in the file
N = len(REALS)  # how many
MODELS = REP["models"]  # models compared
# short names for three models
FUS, GRU, ATT = "Three-network fusion (ours)", "GRU", "Attention (ours, temporal)"
TREES = ["Random Forest", "XGBoost", "LightGBM"]                # tree ensembles
NETS = ["GRU", "LSTM", ATT, FUS]                                # neural models
STAB = REP["stability"]                                         # rank stability per model
CORR = REP["spearman_between_realisations"]                     # rank correlation per pair of realisations
VAR = REP["variance_decomposition"]["relative_to_persistence"]  # variance split relative to persistence
ORDER = sorted([m for m in MODELS if m in STAB], key=lambda m: STAB[m]["mean_rank"])   # consensus order, by mean rank


def _dir(kind, r):  # data or results folder of realisation r
    return os.path.join(RUN, kind if r == 0 else "%s_r%d" % (kind, r))


def stage_b(r):  # stage B results of realisation r
    return json.load(open(os.path.join(_dir("results", r), "stage_b.json")))


def pss_table(r):
    """Persistence skill score of every model in stage_b.json (including the A3 control)."""
    M = stage_b(r)["main"]
    p = M["Persistence"]["RMSE"]
    return {k: 1 - (v["RMSE"] / p) ** 2 for k, v in M.items()}


PSS_ALL = {r: pss_table(r) for r in REALS}  # skill of every model in stage B, per realisation
# skill used for the ranking (from stage H)
PSS = {r: {m: REP["pss"][str(r)][m] for m in MODELS} for r in REALS}
RANK = {r: REP["ranks"][str(r)] for r in REALS}  # ranks per realisation
WINNER = {r: min(MODELS, key=lambda m: RANK[r][m]) for r in REALS}  # winner of each realisation
CONSENSUS_WINNER = ORDER[0]  # best mean rank over all realisations


def v(m):  # skill of model m in every realisation
    return np.array([PSS[r][m] for r in REALS])


# ---------------------------------------------------------------- paired tests across realisations
def paired(a, b):  # fusion against model b: mean gap, wins, Wilcoxon p
    d = v(a) - v(b)
    return dict(mean=float(d.mean()), wins=int((d > 0).sum()), p=float(stats.wilcoxon(d).pvalue))


# fusion against each other model
PAIRED = {m: paired(FUS, m) for m in ORDER if m not in (FUS, "Climatology", "Spatial PINN only")}
_ps = sorted(PAIRED.items(), key=lambda kv: kv[1]["p"])  # smallest p first
_run = 0.0                                               # running maximum for the Holm step
for i, (m, d) in enumerate(_ps):                      # Holm step-down adjustment
    _run = max(_run, min(1.0, (len(_ps) - i) * d["p"]))
    d["p_holm"] = _run

# ---------------------------------------------------------------- family view
# mean skill of the trees, per realisation
FAM_TREES = {r: float(np.mean([PSS[r][m] for m in TREES])) for r in REALS}
FAM_NETS = {r: float(np.mean([PSS[r][m] for m in NETS])) for r in REALS}  # mean skill of the networks
NETS_LEAD = [r for r in REALS if FAM_NETS[r] > FAM_TREES[r]]  # realisations where the networks lead
# share of test targets above the training maximum, in %
DEMAND = {x["realisation"]: 100 * x["frac_test_above_train_max"] for x in X["per_realisation"]}
RATIO = {x["realisation"]: x["ratio"] for x in X["per_realisation"]}  # test max / training max
# stages G and H must agree on the family means
assert all(abs(FAM_TREES[r] - X["by_family"]["trees"]["mean_pss_by_realisation"][i]) < 1e-9
           for i, r in enumerate(REALS)), "stage_g and stage_h disagree on the family means"
_d = np.array([DEMAND[r] for r in REALS])  # demand as an array
# slope of family skill against demand
SLOPE = {"trees": float(np.polyfit(_d, [FAM_TREES[r] for r in REALS], 1)[0]),
         "networks": float(np.polyfit(_d, [FAM_NETS[r] for r in REALS], 1)[0])}
# correlation from stage G
CORR_DEMAND = {k: X["by_family"][k]["corr_with_extrapolation_demand"] for k in ("trees", "networks")}
WITH_DEMAND = [r for r in REALS if DEMAND[r] > 0]  # realisations with some demand
NO_DEMAND = [r for r in REALS if DEMAND[r] == 0]   # and with none


# ---------------------------------------------------------------- agreement against number of realisations
def _winners(reals):  # models with the best mean rank over a set of realisations, and all mean ranks
    mr = {m: np.mean([RANK[r][m] for r in reals]) for m in MODELS}  # mean rank per model
    best = min(mr.values())
    return {m for m in MODELS if abs(mr[m] - best) < 1e-12}, [mr[m] for m in MODELS]


def agreement(k):                                  # compare disjoint sets of k realisations
    rho, same = [], []                             # rank correlation and same winner, per split
    for A in itertools.combinations(REALS, k):     # first set
        rest = [r for r in REALS if r not in A]    # the rest
        for B in itertools.combinations(rest, k):  # second set, taken from the rest
            if min(A) > min(B):
                continue                                  # each unordered split once
            wa, ma = _winners(A)
            wb, mb = _winners(B)
            rho.append(stats.spearmanr(ma, mb)[0])  # do the two sets rank the models alike?
            same.append(bool(wa & wb))              # do they share a winner?
    rho = np.array(rho)
    # number of splits, median, 5th percentile, share below 0.5, share with the same winner
    return dict(n=len(rho), median=float(np.median(rho)), p5=float(np.percentile(rho, 5)),
                below_half=float((rho < 0.5).mean()), same_winner=float(np.mean(same)))


AGREE = {k: agreement(k) for k in range(1, N // 2 + 1)}  # k = 1 to 5
_cv = np.array(list(CORR.values()))                      # all pairwise correlations
# their range and median
SPEAR = dict(n=len(_cv), min=float(_cv.min()), median=float(np.median(_cv)), max=float(_cv.max()))
_nz = [c for k, c in CORR.items() if "0" not in k.split("-")]  # pairs without realisation 0
SPEAR_NO0 = dict(median=float(np.median(_nz)), min=float(min(_nz)))
_lm = [m for m in MODELS if m != "Climatology"]  # models without climatology
# pairwise rank correlations without climatology
_c1 = [stats.spearmanr([RANK[a][m] for m in _lm], [RANK[b][m] for m in _lm])[0]
       for a, b in itertools.combinations(REALS, 2)]
SPEAR_NOCLIM = dict(median=float(np.median(_c1)), min=float(min(_c1)))
R0_PAIRS = {k: c for k, c in CORR.items() if k.split("-")[0] == "0"}  # pairs with realisation 0


def consensus_without(r_out):  # consensus order with one realisation left out
    reals = [r for r in REALS if r != r_out]
    return sorted(ORDER, key=lambda m: np.mean([RANK[r][m] for r in reals]))


# ---------------------------------------------------------------- the corpora
def corpus(r):  # event counts and the split of one realisation's corpus
    ev = pd.read_csv(os.path.join(_dir("data", r), "flood_events.csv"),
                     parse_dates=["start_time", "end_time"]).sort_values("start_time").reset_index(drop=True)
    n = len(ev)  # number of events
    i_tr, i_va = int(.70 * n), int(.85 * n)                   # as stage_b_models.py splits them
    # hours of overlap between consecutive events
    ov = [(ev.end_time[i] - ev.start_time[i + 1]).total_seconds() / 3600 for i in range(n - 1)]
    return dict(events=n, peak_min=float(ev.peak_depth.min()), peak_max=float(ev.peak_depth.max()),
                split=(i_tr, i_va - i_tr, n - i_va), overlapping_pairs=int(sum(o > 0 for o in ov)),
                train_val_h=max(0.0, ov[i_tr - 1]), val_test_h=max(0.0, ov[i_va - 1]))


CORPUS = {r: corpus(r) for r in REALS}  # corpus facts per realisation
# overlaps at the split boundaries, if any
BOUNDARY_OVERLAPS = [(r, side, CORPUS[r][key]) for r in REALS
                     for side, key in (("training and validation", "train_val_h"), ("validation and test", "val_test_h"))
                     if CORPUS[r][key] > 0]

if __name__ == "__main__":  # print the numbers when run on its own
    print("source:", os.path.basename(REP_FILE), "| realisations:", REALS)
    print("consensus:", [(m, round(STAB[m]["mean_rank"], 1)) for m in ORDER])
    print("winners:", WINNER)
    for m, d in PAIRED.items():
        print("  fusion vs %-28s wins %2d/%d  p %.4f  Holm %.4f" % (m, d["wins"], N, d["p"], d["p_holm"]))
    print("agreement:", {k: {kk: round(vv, 3) for kk, vv in a.items()} for k, a in AGREE.items()})
    print("spearman:", SPEAR, "| without R0:", SPEAR_NO0, "| without climatology:", SPEAR_NOCLIM)
    print("nets lead in", NETS_LEAD, "| demand:", DEMAND, "| slopes:", SLOPE)
    print("overlaps at split boundaries:", BOUNDARY_OVERLAPS)
    print("consensus without R6:", consensus_without(6)[:5])
