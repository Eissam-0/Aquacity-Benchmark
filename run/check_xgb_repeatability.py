"""Is XGBoost's tree fit with 24 outputs repeatable across thread counts?

The replication analysis refits every tree baseline. Random forest and LightGBM
reproduce the original run to four decimals, XGBoost does not. This refits XGBoost
on realisation 0 with the original settings at several thread counts, and twice at
the same count, to separate thread dependence from randomness between runs.
"""
import os, sys, time, json
import numpy as np
import xgboost as xgb
sys.stdout.reconfigure(encoding="utf-8")  # utf-8 output on any console
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")  # results of realisation 0

c = np.load(os.path.join(RES, "datasets.npz"))  # datasets of realisation 0, saved by stage B
Xtr, Ytr, Xte, Yte, Mte = c["Xtr"], c["Ytr"], c["Xte"], c["Yte"], c["Mte"]  # train and test sets


def flat(X):  # same flat rows as stage B
    r = X[:, :, 1]; s = X[:, :, 5]; q = X[:, :, 8]
    return np.column_stack([X[:, -1, :], r.sum(1), r.max(1), r[:, -6:].sum(1), r[:, -12:].sum(1),
                            s.max(1), X[:, :, 0].mean(1), X[:, :, 2].max(1), X[:, :, 3].min(1),
                            q.max(1), q[:, -6:].mean(1)])


Ftr, Fte = flat(Xtr), flat(Xte)  # flat rows
mp = np.mean((Yte - np.repeat(Mte[:, 2:3], 24, axis=1)) ** 2)  # persistence MSE on the test set
orig = json.load(open(os.path.join(RES, "stage_b.json")))["main"]  # the original stage B results
target = 1 - (orig["XGBoost"]["RMSE"] / orig["Persistence"]["RMSE"]) ** 2  # XGBoost skill in the original run
print("original run PSS %+.4f   xgboost %s" % (target, xgb.__version__), flush=True)
out = {}                  # skills by thread count
for nj in (4, 4, 8, 16):  # 4 twice to check repeats at the same count, then 8 and 16
    t = time.time()       # timer
    # same settings as stage B, only n_jobs changes
    m = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, n_jobs=nj, random_state=0,
                         multi_strategy="multi_output_tree").fit(Ftr, Ytr)
    p = np.clip(m.predict(Fte), 0, None)          # test forecast, no negative depths
    s = 1 - np.mean((Yte - p) ** 2) / mp          # persistence skill score
    out.setdefault(str(nj), []).append(float(s))  # store it
    print("n_jobs=%-3d PSS %+.4f   (%.0f s)" % (nj, s, time.time() - t), flush=True)
json.dump({"original": target, "refits": out}, open(os.path.join(RES, "xgb_repeatability.json"), "w"), indent=1)
