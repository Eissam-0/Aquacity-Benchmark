# -*- coding: utf-8 -*-
"""Stage G: how far each test set goes beyond the training range.

The split is in time order, so the test events are the latest ones. When they are
deeper than anything seen in training, a model that cannot go past its training
range has no way to forecast them. This script measures that share for each
realisation and puts it next to the skill of each model family.

    python stage_g_extrapolation.py         realisations 0, 1, 2  -> results/extrapolation.json
    python stage_g_extrapolation.py all     every finished one    -> results/extrapolation_all.json
"""
import os, json, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script
ALL = "all" in sys.argv[1:]  # 'all' reads every finished realisation
OUT = f"{HERE}/results/extrapolation{'_all' if ALL else ''}.json"  # output file
rows = []  # one row per realisation
for r in (range(64) if ALL else (0, 1, 2)):  # 0, 1, 2 by default
    sfx = "" if r == 0 else f"_r{r}"  # folder suffix: none for 0, _rN for the others
    dz = f"{HERE}/results{sfx}/datasets.npz"  # datasets from stage B
    bj = f"{HERE}/results{sfx}/stage_b.json"  # results from stage B
    if not (os.path.exists(dz) and os.path.exists(bj)):  # skip realisations without results
        continue
    B = json.load(open(bj))
    if "main" not in B or "runtime_s" not in B:      # run still in progress
        continue
    z = np.load(dz); ytr, yte = z["Ytr"], z["Yte"]  # training and test targets
    M = B["main"]  # main results table
    pers = M["Persistence"]["RMSE"]  # persistence RMSE
    pss = lambda k: 1 - (M[k]["RMSE"]/pers)**2 if k in M else None  # persistence skill score of model k
    rows.append({
        "realisation": r,
        "train_max": float(ytr.max()),        # deepest training target (m)
        "test_max": float(yte.max()),         # deepest test target (m)
        "ratio": float(yte.max()/ytr.max()),  # how much deeper the test goes
        # share of test targets above the training maximum
        "frac_test_above_train_max": float((yte > ytr.max()).mean()),
        "pss": {k: pss(k) for k in  # skill of the seven models
                ["Random Forest", "XGBoost", "LightGBM", "GRU", "LSTM",
                 "Attention (ours, temporal)", "Three-network fusion (ours)"]
                if k in M},
    })

# association between extrapolation demand and skill, by model family
trees = ["Random Forest", "XGBoost", "LightGBM"]  # tree ensembles
nets = ["GRU", "LSTM", "Attention (ours, temporal)", "Three-network fusion (ours)"]  # neural models
dem = np.array([x["frac_test_above_train_max"] for x in rows])  # demand of each realisation
summary = {}
for fam, members in [("trees", trees), ("networks", nets)]:
    # skill of each member, per realisation
    vals = np.array([[x["pss"][m] for m in members if m in x["pss"]] for x in rows])
    mean_by_real = vals.mean(axis=1)  # family mean per realisation
    summary[fam] = {
        "mean_pss_by_realisation": [float(v) for v in mean_by_real],
        "mean_pss": float(mean_by_real.mean()),
        "corr_with_extrapolation_demand":
            float(np.corrcoef(dem, mean_by_real)[0, 1]) if len(rows) > 2 else None,
    }

json.dump({"per_realisation": rows, "by_family": summary}, open(OUT, "w"), indent=2)  # save
print("wrote", OUT)
# print a short summary
for x in rows:
    print(f"R{x['realisation']}: test/train max {x['ratio']:.2f}, "
          f"{100*x['frac_test_above_train_max']:.2f}% of test above training max")
for fam, d in summary.items():
    print(f"{fam:9s} mean PSS {d['mean_pss']:+.3f} by realisation "
          f"{[round(v,3) for v in d['mean_pss_by_realisation']]} "
          f"corr with demand {d['corr_with_extrapolation_demand']:+.3f}")
