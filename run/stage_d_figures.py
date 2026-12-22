"""Stage D: figures from the results of realisation 0 (the last one also uses 1 and 2)."""
import os, json                           # paths and the results file
import numpy as np, pandas as pd          # arrays and tables
import matplotlib; matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from flood_hours import load_or_count     # hours above 0.15 m for each event

HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script
DATA, RES = f"{HERE}/data", f"{HERE}/results"      # stage A and stage B outputs of realisation 0
# where the figures go (FIG_DIR, or ../figures)
FIG = os.environ.get("FIG_DIR", os.path.abspath(f"{HERE}/../figures"))
os.makedirs(FIG, exist_ok=True)            # create it if needed
DPI = int(os.environ.get("FIG_DPI", 160))  # dots per inch; 600 for the journal submission
VECTOR = os.environ.get("FIG_PDF", "0") == "1"       # also write a vector PDF of each figure
# same font and grid style for every figure
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":11,
                     "axes.titleweight":"bold","axes.grid":True,"grid.alpha":.3,
                     "figure.dpi":160,"savefig.dpi":DPI,"savefig.bbox":"tight"})
BRAND,BLUE,GREEN,NAVY,RED = "#c2683f","#2b6ca3","#4f9e57","#1c3a5e","#b3402f"  # colours used throughout
def save(n):  # save the current figure, and a PDF copy if asked
    plt.savefig(f"{FIG}/{n}")
    if VECTOR:
        plt.savefig(f"{FIG}/{n.rsplit('.', 1)[0]}.pdf")
    plt.close(); print("wrote", n)

DEM = np.load(f"{DATA}/dem.npy"); ZONE = np.load(f"{DATA}/zone.npy")  # elevation and land use
weather = pd.read_parquet(f"{DATA}/weather.parquet")  # hourly weather
daily = pd.read_parquet(f"{DATA}/daily.parquet")  # daily summary
master = pd.read_csv(f"{DATA}/flood_events.csv", parse_dates=["start_time","end_time"])  # event table
A = json.load(open(f"{DATA}/stage_a_stats.json"))  # stage A summary
# stage B results, if present
B = json.load(open(f"{RES}/stage_b.json")) if os.path.exists(f"{RES}/stage_b.json") else None

# ==== F12: 41 years of climate trends ====
yr = daily.groupby(daily.index.year)                 # group the days by year
years = np.array(sorted(daily.index.year.unique()))  # years in the record
# yearly mean temperature, yearly rain total
tm = yr["temp_mean_C"].mean().values; rt = yr["rain_total_mm"].sum().values
sl = yr["sea_level_max_m"].mean().values*100  # mean of the daily highest sea level, in cm
# days with more than 20 mm of rain, per year
hv = (daily["rain_total_mm"]>20).groupby(daily.index.year).sum().values
# flood events per year
ev_yr = master.groupby(master.start_time.dt.year).size().reindex(years, fill_value=0).values
fig,ax = plt.subplots(2,3,figsize=(15,7))  # 2 x 3 panels
# one panel per yearly series; the last panel is the peak depth histogram
for a,(v,t,c,yl) in zip(ax.flat,[
    (tm,"Yearly mean temperature","crimson","°C"),(rt,"Annual rainfall",BLUE,"mm"),
    (sl,"Mean annual sea level",NAVY,"cm"),(hv,"Days with >20 mm rain","darkorange","days"),
    (ev_yr,"Flood events detected","purple","events"),(None,None,None,None)]):
    if v is None:  # the last panel
        pk = master.peak_depth.values
        a.hist(pk, bins=20, color=BRAND, edgecolor="k", lw=.4)
        a.set_title("Event peak-depth distribution"); a.set_xlabel("peak depth (m)"); a.set_ylabel("events")
        continue
    a.plot(years, v, "o-", color=c, ms=3, lw=1.2)  # yearly values
    z = np.polyfit(years, v, 1)                    # straight line trend
    a.plot(years, np.poly1d(z)(years), "--", color="k", alpha=.7, lw=1,
           label=f"trend {z[0]:+.3f}/yr")
    a.set_title(t); a.set_ylabel(yl); a.legend(fontsize=8); a.tick_params(axis="x", rotation=45)
plt.tight_layout(); save("fig12_climate_trends.png")

# ==== F13: event characteristics ====
fig,ax = plt.subplots(1,3,figsize=(14,3.8))
fh = load_or_count(DATA)  # hours above 0.15 m, per event (counted from the event files if needed)
ax[0].hist(fh, bins=18, color=BLUE, edgecolor="k", lw=.4)
ax[0].set_title("(a) Hours above the hazard depth")
ax[0].set_xlabel("hours > 0.15 m"); ax[0].set_ylabel("events")
tc = master.trigger.value_counts()  # events per trigger
ax[1].bar(range(len(tc)), tc.values, color=[BRAND,GREEN,NAVY][:len(tc)])
ax[1].set_xticks(range(len(tc)))
ax[1].set_xticklabels([s.replace("_", " ").capitalize() for s in tc.index], fontsize=9)
ax[1].set_title("(b) Dominant physical trigger"); ax[1].set_ylabel("events")
for i, v in enumerate(tc.values):
    ax[1].text(i, v, str(int(v)), ha="center", va="bottom", fontsize=9)
# peak depth against flooded area
ax[2].scatter(master.peak_depth, master.flooded_cells, s=16, color=BRAND, alpha=.7)
ax[2].set_title("(c) Peak depth vs flooded area"); ax[2].set_xlabel("peak depth (m)")
ax[2].set_ylabel("cells flooded > 0.15 m")
ax[2].set_xscale("log"); ax[2].set_yscale("log")  # log axes
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
_xt = [0.2, 0.5, 1, 2, 3]  # tick values for the x axis
ax[2].xaxis.set_major_locator(FixedLocator(_xt)); ax[2].xaxis.set_minor_locator(NullLocator())
ax[2].xaxis.set_major_formatter(FixedFormatter([str(v) for v in _xt]))
plt.tight_layout(); save("fig13_event_characteristics.png")

# ==== F14: worst event snapshots ====
w = master.sort_values("peak_depth", ascending=False).iloc[0]  # event with the deepest water
d = np.load(f"{DATA}/events/{w.file}")["depths"].astype(np.float32)  # its hourly depth maps
SMASK = np.load(f"{DATA}/score_mask.npy").astype(bool)  # scoring mask
pk_t = np.max(d, axis=(1,2), where=SMASK[None], initial=0.0)  # peak depth on scored land, every hour
area_t = ((d > 0.15) & SMASK[None]).sum(axis=(1,2))  # scored cells above 0.15 m, every hour
# hour of the largest extent and hour of the deepest water
t_area, t_depth = int(np.argmax(area_t)), int(np.argmax(pk_t))
# four moments: rising, largest extent, extent receding, deepest water
rising = max(0, t_area - 2)                              # 2 h before the largest extent
receding = int(round((t_area + t_depth) / 2))            # halfway between the two peaks
idxs = sorted(set([rising, t_area, receding, t_depth]))  # drop duplicates, in time order
labels = {rising: "rising", t_area: "maximum extent", receding: "extent receding", t_depth: "maximum depth"}
hs = LightSource(315, 45).hillshade(DEM, vert_exag=2)  # shaded relief
land = ZONE != 0                                       # land cells
fig, ax = plt.subplots(1, len(idxs), figsize=(4 * len(idxs), 4.4))
vmax = float(pk_t.max())  # same colour scale on every panel
for a, t in zip(ax, idxs):
    a.imshow(hs, cmap="gray", origin="lower", vmin=0, vmax=1)  # relief
    a.imshow(np.where(~land, 1.0, np.nan), cmap="Greys", vmin=0, vmax=4, origin="lower")  # sea in light grey
    m = np.where(land & (d[t] > 0.05), d[t], np.nan)  # show water deeper than 5 cm on land
    im = a.imshow(m, cmap="Blues", vmin=0, vmax=vmax, origin="lower")
    a.set_title(f"{labels[t]}\nt = {t} h, {area_t[t]:,} cells > 0.15 m\npeak {pk_t[t]:.2f} m",
                fontsize=10, fontweight="normal")
    a.axis("off")
plt.colorbar(im, ax=ax, shrink=.75, label="flood depth (m)")
save("fig14_event_snapshots.png")

if B is None:  # the result figures need stage B
    print("stage_b.json not present - skipping result figures"); raise SystemExit

# ==== F15: main comparison ====
main = B["main"]; order = sorted(main, key=lambda k: main[k]["NSE"])  # models sorted by NSE
HOR = B["dataset"]["horizon"]  # 24 lead times
SPLABS = list(B["spatial"]["Spatial PINN (ours)"].keys())  # t+1h, t+6h, t+24h
names = list(order); vals = [main[k]["NSE"] for k in names]  # names and NSE values
lo = [main[k]["NSE_CI"][0] for k in names]; hi = [main[k]["NSE_CI"][1] for k in names]  # bootstrap interval
cols = [BRAND if "ours" in n else "#8fa8bf" for n in names]  # our models in colour, the rest in grey
fig,ax = plt.subplots(figsize=(9,5))
# horizontal bars with the 95% intervals
ax.barh(range(len(names)), vals, color=cols,
        xerr=[np.array(vals)-np.array(lo), np.array(hi)-np.array(vals)],
        error_kw=dict(ecolor="#444", lw=1, capsize=3))
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=9)
ax.set_xlabel("Nash-Sutcliffe efficiency (higher is better)")
ax.axvline(0, color="k", lw=.8)  # zero line
plt.tight_layout(); save("fig15_main_comparison.png")

# ==== F16: skill by lead time ====
fig,ax = plt.subplots(1,2,figsize=(12,4))
# models shown, if present
show = ["Three-network fusion (ours)","Attention (ours, temporal)","LightGBM","XGBoost",
        "Random Forest","LSTM","GRU","Persistence"]
show = [s for s in show if s in main]
H = range(1, HOR+1)  # lead times 1..24
for s in show:
    st = "-o" if "ours" in s else "--"  # solid line for our models
    # RMSE and NSE per lead time
    ax[0].plot(H,[main[s]["per_h"][f"t+{h}"]["RMSE"] for h in H], st, lw=2 if "ours" in s else 1.2,
               ms=3, markevery=4, label=s, color=BRAND if "fusion" in s else None)
    ax[1].plot(H,[main[s]["per_h"][f"t+{h}"]["NSE"] for h in H], st, lw=2 if "ours" in s else 1.2,
               ms=3, markevery=4, label=s, color=BRAND if "fusion" in s else None)
ax[0].set_xlabel("lead time (h)"); ax[0].set_ylabel("RMSE (m)"); ax[0].set_title("(a) Error by lead time")
ax[1].set_xlabel("lead time (h)"); ax[1].set_ylabel("NSE"); ax[1].set_title("(b) Skill by lead time")
ax[1].legend(fontsize=7, ncol=2)
plt.tight_layout(); save("fig16_per_horizon.png")

# ==== F17: spatial field ====
sp = B["spatial"]  # spatial network results
fig,ax = plt.subplots(1,3,figsize=(13,3.8))
labs = SPLABS
mods = list(sp.keys()); x = np.arange(len(labs)); wdt = .26  # models, lead times, bar width
for i,m in enumerate(mods):                                  # one bar per model in each panel
    ax[0].bar(x+i*wdt, [sp[m][l]["RMSE"] for l in labs], wdt, label=m)
    ax[1].bar(x+i*wdt, [sp[m][l]["mask_CSI"] for l in labs], wdt, label=m)
    ax[2].bar(x+i*wdt, [sp[m][l]["NSE"] for l in labs], wdt, label=m)
# panel titles and labels
for a,t,yl in zip(ax,["(a) Field RMSE","(b) Flood-extent CSI","(c) Field NSE"],["m","CSI","NSE"]):
    a.set_xticks(x+wdt); a.set_xticklabels(labs); a.set_title(t); a.set_ylabel(yl)
ax[0].legend(fontsize=7)
plt.tight_layout(); save("fig17_spatial_skill.png")

# ==== F18: uncertainty ====
P = np.load(f"{RES}/preds.npz")                       # attention forecast on the test set
Yte, am, asd = P["Yte"], P["att_mean"], P["att_std"]  # targets, mean, spread
fig,ax = plt.subplots(1,3,figsize=(14,3.9))
o = Yte.ravel(); m = am.ravel(); s = asd.ravel()  # flattened
ax[0].scatter(o, m, s=5, alpha=.25, color=BLUE)   # forecast against target
lim = [0, max(o.max(), m.max())*1.05]             # range of the 1:1 line
ax[0].plot(lim, lim, "k--", lw=1); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
ax[0].set_xlabel("observed peak depth (m)"); ax[0].set_ylabel("predicted (m)")
ax[0].set_title("(a) Predicted vs observed")
qs = np.linspace(.05,.95,19); emp=[]  # nominal coverage levels, 5% to 95%
for q in qs:
    z = sstats_norm_ppf = None  # not used
    from scipy.stats import norm
    # share of errors inside the normal interval
    emp.append(float(np.mean(np.abs(o-m) <= norm.ppf(0.5+q/2)*np.maximum(s,1e-6))))
ax[1].plot(qs, emp, "o-", color=BRAND); ax[1].plot([0,1],[0,1],"k--",lw=1)
ax[1].set_xlabel("nominal coverage"); ax[1].set_ylabel("empirical coverage")
ax[1].set_title("(b) Reliability of prediction intervals")
k = np.argsort(-Yte.max(1))[:1]                    # test window with the deepest peak
ev = int(k[0]); hh = np.arange(1, Yte.shape[1]+1)  # its index and the lead times
ax[2].plot(hh, Yte[ev], "ko-", label="observed")
ax[2].plot(hh, am[ev], "s-", color=BRAND, label="predicted")
# band of 2 standard deviations
ax[2].fill_between(hh, am[ev]-2*asd[ev], am[ev]+2*asd[ev], color=BRAND, alpha=.25, label="95% band")
ax[2].set_xlabel("lead time (h)"); ax[2].set_ylabel("peak depth (m)")
ax[2].set_title("(c) Worst test event"); ax[2].legend(fontsize=8)
plt.tight_layout(); save("fig18_uncertainty.png")

# ==== F19: ablations ====
ab = B["ablations"]; a5 = ab["A5: NSE drop when feature removed"]  # ablation results; A5 feature drops
fig,ax = plt.subplots(1,2,figsize=(12,4))
items = sorted(a5.items(), key=lambda kv: kv[1])  # smallest drop first
# readable names of the inputs
VARNAME = {"state": "Antecedent flood depth", "rain": "Rainfall", "sea_level": "Sea level",
           "pressure": "Atmospheric pressure", "hod": "Hour of day", "humidity": "Relative humidity",
           "wind": "Wind speed", "doy": "Day of year", "temp": "Air temperature"}
ax[0].barh([VARNAME.get(i[0], i[0]) for i in items], [i[1] for i in items], color=BLUE)
ax[0].set_xlabel("NSE lost when the variable is removed"); ax[0].set_title("(a) Forcing-variable contribution")
# A3 component ablation
names2 = ["Three-network\nfusion (ours)","Fusion without\nvision","Temporal\nonly","Spatial\nonly"]
vals2 = [ab["Full stack (fusion + physics)"]["NSE"], ab["A3: fusion without vision"]["NSE"],
         ab["A3: temporal only"]["NSE"], ab["A3: spatial only"]["NSE"]]
ax[1].bar(names2, vals2, color=[BRAND,"#d8a68c","#8fa8bf","#8fa8bf"])
ax[1].tick_params(axis="x", labelsize=8)
ax[1].set_ylabel("NSE"); ax[1].set_title("(b) Component ablation (A3)")
for i,v in enumerate(vals2): ax[1].text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
plt.tight_layout(); save("fig19_ablations.png")

# ==== F20: physics ablation on the field ====
fig,ax = plt.subplots(figsize=(7,4))
labs=SPLABS; x=np.arange(len(SPLABS)); wdt=.35  # lead times and bar width
ax.bar(x-wdt/2, [sp["Spatial PINN (ours)"][l]["RMSE"] for l in labs], wdt, label="with physics (ours)", color=BRAND)
ax.bar(x+wdt/2, [sp["CNN without physics (A1)"][l]["RMSE"] for l in labs], wdt, label="without physics (A1)", color="#8fa8bf")
ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylabel("field RMSE (m)")
ax.legend()
plt.tight_layout(); save("fig20_physics_ablation.png")

# ==== F21: replication across realisations, and the extrapolation mechanism ====
import glob
reps = {}  # stage B results of realisations 0 to 2
for rr in (0, 1, 2):
    fp = f"{HERE}/results{'' if rr==0 else '_r%d'%rr}/stage_b.json"  # results/, results_r1/, results_r2/
    if os.path.exists(fp):
        reps[rr] = json.load(open(fp))
if len(reps) > 1:  # needs at least two
    # model families
    fam = {"Tree ensembles": ["Random Forest", "XGBoost", "LightGBM"],
           "Neural models": ["GRU", "LSTM", "Attention (ours, temporal)",
                             "Three-network fusion (ours)"]}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    keys = [k for k in reps[0]["main"] if k != "Climatology"]  # every model except climatology
    pss = {}
    for rr, Br in reps.items():
        p = Br["main"]["Persistence"]["RMSE"]  # persistence RMSE
        # persistence skill score: 1 - (RMSE / RMSE of persistence)^2
        pss[rr] = {k: 1-(Br["main"][k]["RMSE"]/p)**2 for k in keys if k in Br["main"]}
    order = sorted(keys, key=lambda k: -np.mean([pss[r].get(k, np.nan) for r in pss]))  # order by mean skill
    xs = np.arange(len(order))
    for i, rr in enumerate(sorted(pss)):
        ax[0].bar(xs + i*0.26, [pss[rr].get(k, 0) for k in order], 0.26, label=f"realisation {rr}")
    ax[0].axhline(0, color="k", lw=.8)
    ax[0].set_xticks(xs + 0.26); ax[0].set_xticklabels(order, rotation=35, ha="right", fontsize=7)
    ax[0].set_ylabel("persistence skill score")
    ax[0].set_title("(a) Skill by model and realisation")
    ax[0].legend(fontsize=8)
    xf = f"{HERE}/results/extrapolation.json"  # extrapolation results from stage G
    if os.path.exists(xf):
        X = json.load(open(xf)); per = X["per_realisation"]; by = X["by_family"]
        # share of test targets above the training maximum, in %
        dem = [100*x["frac_test_above_train_max"] for x in per]
        for nm, col in [("trees", BRAND), ("networks", BLUE)]:  # one line per family
            ax[1].plot(dem, by[nm]["mean_pss_by_realisation"], "o-", color=col, ms=7,
                       label="Tree ensembles" if nm == "trees" else "Neural models")
        for i, x in enumerate(per):  # label each point with its realisation
            ax[1].annotate(f"R{x['realisation']}", (dem[i], by["trees"]["mean_pss_by_realisation"][i]),
                           textcoords="offset points", xytext=(6, -10), fontsize=8)
        ax[1].axhline(0, color="k", lw=.8, ls=":")
        ax[1].margins(x=0.10, y=0.12)  # keep the R0 to R2 labels inside the axes
        ax[1].set_xlabel("held-out targets above the training maximum (%)")
        ax[1].set_ylabel("mean persistence skill score")
        ax[1].set_title("(b) Skill against extrapolation demand")
        ax[1].legend(fontsize=8)
    plt.tight_layout(); save("fig21_replication.png")

print("STAGE D COMPLETE")
