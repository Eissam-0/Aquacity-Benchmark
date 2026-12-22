"""Stage B: datasets, models and scores for one realisation.
Builds the temporal, spatial and imagery datasets, trains the three networks, the
tree baselines and the reference forecasts, and writes every score to
results/stage_b.json (results_rN/ for realisation N).

    python stage_b_models.py 0            full run, with the small hyperparameter search
    python stage_b_models.py 3 --light    main comparison only, no search, no ablations
"""
import os, json, time, math, warnings  # standard library
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")                       # keeps the log readable
import torch, torch.nn as nn, torch.nn.functional as F  # the networks
from torch.utils.data import DataLoader, TensorDataset  # batches for training
from sklearn.ensemble import RandomForestRegressor      # random forest baseline
from scipy import stats as sstats                       # normal distribution and Wilcoxon test
import xgboost as xgb, lightgbm as lgb                  # the two boosted tree baselines

import sys  # for the command line arguments
REAL  = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # realisation number, first argument
LIGHT = "--light" in sys.argv  # main comparison only (used for realisations 1 to 9)
HERE = os.path.dirname(os.path.abspath(__file__))  # folder of this script
DATA = os.path.join(HERE, "data" if REAL == 0 else f"data_r{REAL}")  # stage A output of this realisation
RES  = os.path.join(HERE, "results" if REAL == 0 else f"results_r{REAL}")  # where the results go
os.makedirs(RES, exist_ok=True)  # create it if needed
torch.manual_seed(0); np.random.seed(0)  # same random start every run
# threads for the sequence models and for the convolutional ones
NT_SEQ, NT_CONV = 4, max(4, os.cpu_count()-4)
torch.set_num_threads(NT_SEQ)  # sequence models first
T0 = time.time()               # start time
# print a message with the time since the start
def log(m): print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)

DEM = np.load(f"{DATA}/dem.npy"); ZONE = np.load(f"{DATA}/zone.npy")  # elevation and land use maps
# impervious fraction and drain capacity
IMPERM = np.load(f"{DATA}/imperm.npy"); DRAIN = np.load(f"{DATA}/drain.npy")
weather = pd.read_parquet(f"{DATA}/weather.parquet")  # hourly weather
# the event table from stage A
master = pd.read_csv(f"{DATA}/flood_events.csv", parse_dates=["start_time","end_time"])
log(f"loaded {len(master)} events, weather {weather.shape}")

WCOLS = ["temp_C","rain_mm","wind_ms","pressure_hPa","humidity_pct","sea_level_m"]  # the six weather inputs
# 30 h input window, 24 h ahead, 96 x 96 cell tiles, 0.15 m hazard depth
WIN, HOR, CROP, HAZ = 30, 24, 96, 0.15
SPH = [1, 6, 24]  # lead times of the spatial network (hours)
# floods are scored on developed land above the highest still water level, so the
# tide or a surge alone can never flood a scored cell
URBAN = np.load(f"{DATA}/score_mask.npy")  # scoring mask from stage A
log(f"scoring cells: {int(URBAN.sum()):,} of {URBAN.size:,} ({100*URBAN.mean():.1f}%)")

# ================ temporal split by event (no leakage) ================
ev_sorted = master.sort_values("start_time").reset_index(drop=True)  # events in time order
# first 70% train, next 15% validation, last 15% test
n_ev = len(ev_sorted); i_tr, i_va = int(.70*n_ev), int(.85*n_ev)
# the three sets of events
split = {"train": ev_sorted.iloc[:i_tr], "val": ev_sorted.iloc[i_tr:i_va], "test": ev_sorted.iloc[i_va:]}
log(f"event split  train={len(split['train'])} val={len(split['val'])} test={len(split['test'])}")

def depths_of(row):  # hourly depth maps of one event
    return np.load(f"{DATA}/events/{row['file']}")["depths"].astype(np.float32)

def srcs_of(row):  # hourly net source maps of one event
    return np.load(f"{DATA}/events/{row['file']}")["srcs"].astype(np.float32)

# O(1) positional access to the hourly forcing (pandas .loc on 359k rows is far too slow)
W0 = weather.index[0]  # first hour of the record
WARR = weather[WCOLS].to_numpy(np.float32)  # weather as a float32 array
WDOY = (weather.index.dayofyear.to_numpy(np.float32)/365.).astype(np.float32)  # day of year, scaled to 0..1
WHOD = (weather.index.hour.to_numpy(np.float32)/24.).astype(np.float32)  # hour of day, scaled to 0..1
# 8 inputs per hour: 6 weather values, day of year, hour
WFEAT = np.column_stack([WARR, WDOY, WHOD]).astype(np.float32)
def hidx(ts):  # time stamp to row number
    return int((pd.Timestamp(ts) - W0).total_seconds() // 3600)

# ================ temporal dataset: from 30 h of inputs, the peak depth of each of the next 24 h ================
def build_temporal(df):  # one sample per hour of each event
    X, Y, META = [], [], []  # inputs, targets, and (event id, hour, last known peak)
    for _, r in df.iterrows():  # each event
        d = depths_of(r); T = len(d); t0 = pd.Timestamp(r.start_time)  # depths, number of hours, start time
        pk = np.max(d, axis=(1,2), where=URBAN[None], initial=0.0)  # peak depth on scored land, every hour
        base = hidx(t0)  # first row of the event in the weather arrays
        for t in range(WIN, T-HOR):  # every hour with 30 h before it and 24 h after
            a = base + t - WIN  # row where the input window starts
            if a < 0 or a + WIN > len(WFEAT): continue  # skip windows that fall off the record
            hist = pk[t-WIN:t].astype(np.float32)[:, None]  # past 30 h of the peak depth, the 9th input
            X.append(np.concatenate([WFEAT[a:a+WIN], hist], axis=1))  # 8 forcing columns + past depth
            Y.append(pk[t:t+HOR].astype(np.float32))  # peak depth for the next 24 h
            # event id, hour, current depth (the persistence forecast)
            META.append((int(r.event_id), t, float(pk[t-1])))
    return np.array(X), np.array(Y), np.array(META, dtype=np.float64)

CACHE=f"{RES}/datasets.npz"  # datasets are cached after the first build
if os.path.exists(CACHE):    # reuse them if present
    _c=np.load(CACHE)
    # temporal (X, Y, meta), spatial (Sx, Sy, mask) and imagery (Ix, Iy), for train, val and test
    Xtr,Ytr,Mtr,Xva,Yva,Mva,Xte,Yte,Mte = (_c[k] for k in
        ["Xtr","Ytr","Mtr","Xva","Yva","Mva","Xte","Yte","Mte"])
    Sxtr,Sytr,Sltr,Sxva,Syva,Slva,Sxte,Syte,Slte = (_c[k] for k in
        ["Sxtr","Sytr","Sltr","Sxva","Syva","Slva","Sxte","Syte","Slte"])
    Ixtr,Iytr,Ixva,Iyva,Ixte,Iyte = (_c[k] for k in ["Ixtr","Iytr","Ixva","Iyva","Ixte","Iyte"])
    log("datasets loaded from cache")
    _CACHED=True  # skip the building below
else:
    _CACHED=False
    Xtr, Ytr, Mtr = build_temporal(split["train"])  # training events
    Xva, Yva, Mva = build_temporal(split["val"])    # validation events
    Xte, Yte, Mte = build_temporal(split["test"])   # test events
log(f"temporal  train {Xtr.shape} val {Xva.shape} test {Xte.shape}")
# input mean and spread, from the training windows only
mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0); sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
nz = lambda A: (A-mu)/sd  # standardise the inputs

# ================ spatial dataset ================
# random 96 x 96 tiles: 6 anchor hours per event, 6 tiles per hour
def build_spatial(df, n_tiles=6, anchors=6, seed=42):
    rng = np.random.default_rng(seed); G = DEM.shape[0]; X, Y, L = [], [], []  # own generator for the tiles
    for _, r in df.iterrows():
        # depths, sources, number of hours, start time
        d = depths_of(r); q = srcs_of(r); T = len(d); t0 = pd.Timestamp(r.start_time)
        # 6 anchor hours spread over the event
        for t in np.linspace(0, max(T-SPH[-1]-1,0), anchors, dtype=int):
            _a = hidx(t0)+int(t)  # row of that hour in the weather arrays
            rain = float(WARR[_a,1]) if 0 <= _a < len(WARR) else 0.0  # rain at that hour (mm)
            h0 = d[t]; rf = np.full_like(h0, rain); q0 = q[t]  # current depth, rain as a map, net source map
            for _ in range(n_tiles):  # 6 random tiles
                # top left corner of the tile
                y0 = int(rng.integers(0, G-CROP)); x0 = int(rng.integers(0, G-CROP))
                s = (slice(y0,y0+CROP), slice(x0,x0+CROP))  # the tile as a slice
                # 6 input channels: elevation, depth, rain, impervious fraction, drain capacity, source
                X.append(np.stack([DEM[s], h0[s], rf[s], IMPERM[s], DRAIN[s], q0[s]]).astype(np.float32))
                # targets: depth 1, 6 and 24 h later
                Y.append(np.stack([d[min(t+h,T-1)][s] for h in SPH]).astype(np.float32))
                L.append(URBAN[s])  # scoring mask of the tile
    return np.array(X), np.array(Y), np.array(L)

if not _CACHED:
    Sxtr, Sytr, Sltr = build_spatial(split["train"])
    Sxva, Syva, Slva = build_spatial(split["val"], seed=7)  # other seeds for validation and test
    Sxte, Syte, Slte = build_spatial(split["test"], seed=11)
log(f"spatial   train {Sxtr.shape} val {Sxva.shape} test {Sxte.shape}")
# mean and spread of each input channel
smu = Sxtr.mean((0,2,3), keepdims=True); ssd = Sxtr.std((0,2,3), keepdims=True)+1e-3

# ================ imagery dataset ================
def render_rgb(zone, dem, flood):  # draws the map like an aerial image, with the flood in blue
    from matplotlib.colors import LightSource
    import matplotlib.pyplot as plt
    ls = LightSource(315, 45)  # light from the north west, 45 degrees up
    # shaded relief as RGB
    rgb = (ls.shade(dem, cmap=plt.cm.terrain, vert_exag=2)[..., :3]*255).astype(np.uint8)
    # one colour per zone
    cols = {0:(30,70,160),1:(240,210,90),2:(170,220,170),3:(200,40,40),
            4:(120,120,120),5:(70,160,70),6:(30,30,30)}
    for zid, c in cols.items():  # blend each zone colour into the relief
        m = zone == zid; rgb[m] = (rgb[m]*0.6 + np.array(c)*0.4).astype(np.uint8)
    a = np.clip(flood/1.5, 0, .85)[..., None]  # water opacity grows with depth, up to 85%
    rgb = (rgb*(1-a) + np.array([50,120,240], np.float32)*a).astype(np.uint8)  # paint the water blue
    # image with channels first, and the flooded mask (> 0.15 m)
    return rgb.transpose(2,0,1), (flood > HAZ).astype(np.uint8)

def build_imagery(df, n_tiles=10, seed=42):  # 10 random tiles from the peak hour of each event
    rng = np.random.default_rng(seed); G = DEM.shape[0]; X, Y = [], []
    for _, r in df.iterrows():
        # depth map at the hour with the deepest water
        d = depths_of(r); peak = d[int(np.argmax(d.max(axis=(1,2))))]
        rgb, mask = render_rgb(ZONE, DEM, peak)  # image and mask
        for _ in range(n_tiles):  # 10 tiles
            y0 = int(rng.integers(0, G-CROP)); x0 = int(rng.integers(0, G-CROP))  # top left corner
            # tile and its mask
            X.append(rgb[:, y0:y0+CROP, x0:x0+CROP]); Y.append(mask[y0:y0+CROP, x0:x0+CROP])
    return np.array(X), np.array(Y)

if not _CACHED:
    # build the imagery sets
    Ixtr, Iytr = build_imagery(split["train"]); Ixva, Iyva = build_imagery(split["val"], seed=7)
    Ixte, Iyte = build_imagery(split["test"], seed=11)
    # save everything so a rerun can skip this part
    np.savez_compressed(CACHE, Xtr=Xtr,Ytr=Ytr,Mtr=Mtr,Xva=Xva,Yva=Yva,Mva=Mva,Xte=Xte,Yte=Yte,Mte=Mte,
        Sxtr=Sxtr,Sytr=Sytr,Sltr=Sltr,Sxva=Sxva,Syva=Syva,Slva=Slva,Sxte=Sxte,Syte=Syte,Slte=Slte,
        Ixtr=Ixtr,Iytr=Iytr,Ixva=Ixva,Iyva=Iyva,Ixte=Ixte,Iyte=Iyte)
    log("datasets cached")
log(f"imagery   train {Ixtr.shape} test {Ixte.shape} | flooded pixel frac {Iytr.mean():.4f}")

# ================= metrics =================
# Nash-Sutcliffe efficiency
def nse(o,p): return float(1 - np.sum((o-p)**2)/max(np.sum((o-o.mean())**2),1e-12))
def kge(o,p):  # Kling-Gupta efficiency
    r = float(np.corrcoef(o,p)[0,1]) if o.std()>0 and p.std()>0 else 0.0  # correlation
    # ratio of spreads and ratio of means
    a = float(p.std()/(o.std()+1e-12)); b = float(p.mean()/(o.mean()+1e-12))
    return float(1-np.sqrt((r-1)**2+(a-1)**2+(b-1)**2))
def rmse(o,p): return float(np.sqrt(np.mean((o-p)**2)))  # root mean squared error
def mae(o,p):  return float(np.mean(np.abs(o-p)))        # mean absolute error
def boot_ci(o,p,fn,n=1000,seed=0):                       # 95% bootstrap interval, 1000 resamples
    rng=np.random.default_rng(seed); N=len(o); v=[]
    for _ in range(n):
        i=rng.integers(0,N,N); v.append(fn(o[i],p[i]))
    return float(np.percentile(v,2.5)), float(np.percentile(v,97.5))
def dm_test(o,p1,p2,h=1):                               # Diebold-Mariano test between two forecasts
    d = (o-p1)**2 - (o-p2)**2; n=len(d); dbar=d.mean()  # loss difference, squared errors
    g0 = np.sum((d-dbar)**2)/n                          # variance of the difference
    s = g0
    for k in range(1,h):  # autocovariance terms when h is above 1
        gk = np.sum((d[k:]-dbar)*(d[:-k]-dbar))/n; s += 2*(1-k/h)*gk
    if s <= 0: return float("nan"), float("nan")
    dmstat = dbar/np.sqrt(s/n)  # test statistic
    return float(dmstat), float(2*(1-sstats.norm.cdf(abs(dmstat))))  # two sided p value
def cat_scores(pred_mask, true_mask):  # scores of a predicted flood mask against the true one
    # true and false positives
    tp = float(np.sum(pred_mask & true_mask)); fp = float(np.sum(pred_mask & ~true_mask))
    fn = float(np.sum(~pred_mask & true_mask))  # misses
    # critical success index, hit rate, false alarm ratio
    csi = tp/max(tp+fp+fn,1e-9); pod = tp/max(tp+fn,1e-9); far = fp/max(tp+fp,1e-9)
    iou = csi  # for a binary mask, IoU equals CSI
    return dict(CSI=csi, POD=pod, FAR=far, IoU=iou)

# ================= temporal models =================
class PosEnc(nn.Module):        # sine and cosine position encoding
    def __init__(s, d, mx=64):  # up to 64 positions
        super().__init__(); pe = torch.zeros(mx,d)
        pos = torch.arange(mx).unsqueeze(1).float()  # positions 0..63
        # wave length of each pair of channels
        div = torch.exp(torch.arange(0,d,2).float()*(-math.log(10000.)/d))
        # sine on even channels, cosine on odd
        pe[:,0::2] = torch.sin(pos*div); pe[:,1::2] = torch.cos(pos*div)
        s.register_buffer("pe", pe.unsqueeze(0))
    def forward(s,x): return x + s.pe[:,:x.size(1)]  # add it to the input

class AttNet(nn.Module):  # temporal network: transformer encoder
    # 9 inputs, width 64, 4 heads, 3 layers, 24 outputs, dropout 0.2
    def __init__(s, f=9, d=64, nh=4, nl=3, hor=HOR, dr=0.2):
        super().__init__(); s.emb = nn.Linear(f,d); s.pe = PosEnc(d)  # input layer and position encoding
        # one encoder layer, feed forward width 4 x d
        L = nn.TransformerEncoderLayer(d, nh, 4*d, dropout=dr, batch_first=True, activation="gelu")
        s.enc = nn.TransformerEncoder(L, nl)  # stack nl of them
        # head: from the last hour's state to the 24 lead times
        s.head = nn.Sequential(nn.Linear(d,128), nn.GELU(), nn.Dropout(dr), nn.Linear(128,hor))
    # softplus keeps the depth positive
    def forward(s,x): return F.softplus(s.head(s.enc(s.pe(s.emb(x)))[:,-1]))

class RNNNet(nn.Module):                                     # LSTM or GRU baseline
    def __init__(s, kind="lstm", f=9, h=64, nl=2, hor=HOR):  # hidden size 64, 2 layers
        super().__init__()
        # the recurrent layers
        s.rnn = (nn.LSTM if kind=="lstm" else nn.GRU)(f, h, nl, batch_first=True, dropout=0.1)
        s.head = nn.Linear(h, hor)  # 24 outputs
    def forward(s,x): return F.softplus(s.head(s.rnn(x)[0][:,-1]))  # last hour's state, kept positive

def batched_forward(model, X, bs=512):  # prediction in batches of 512, no gradients
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.tensor(nz(X[i:i+bs]))).numpy())  # standardised inputs
    return np.concatenate(out)

# keeps the epoch with the lowest validation MAE
def train_seq(model, Xa, Ya, Xb, Yb, epochs=30, bs=256, lr=1e-3, tag=""):
    # shuffled batches of standardised inputs
    dl = DataLoader(TensorDataset(torch.tensor(nz(Xa)), torch.tensor(Ya)), batch_size=bs, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)  # AdamW, small weight decay
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)  # learning rate falls along a cosine
    best, bstate = 1e9, None  # best validation MAE and its weights
    for e in range(epochs):  # each epoch
        t_ep = time.time(); model.train()
        for x,y in dl:
            loss = F.smooth_l1_loss(model(x), y)          # Huber loss
            opt.zero_grad(); loss.backward(); opt.step()  # update the weights
        sch.step()
        v = float(np.mean(np.abs(batched_forward(model, Xb) - Yb)))  # MAE on validation
        # keep the best weights
        if v < best: best, bstate = v, {k:t.clone() for k,t in model.state_dict().items()}
        log(f"  {tag} ep{e+1}/{epochs} valMAE {v:.5f} [{time.time()-t_ep:.0f}s]")
    model.load_state_dict(bstate); log(f"  {tag} best val {best:.5f}")  # go back to the best epoch
    return model

def seq_predict(model, X, mc=0, bs=512):                # mc > 0: Monte Carlo dropout with mc passes
    if mc == 0: return batched_forward(model, X), None  # plain prediction
    model.train(); acc=[]; acc2=[]                      # dropout stays on
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.tensor(nz(X[i:i+bs]))
            P = np.stack([model(xb).numpy() for _ in range(mc)])  # mc passes on the same batch
            acc.append(P.mean(0)); acc2.append(P.std(0))  # mean and spread of the passes
    model.eval(); return np.concatenate(acc), np.concatenate(acc2)

RESULTS = {}  # all scores, saved to stage_b.json
def ckpt():   # write the results so far
    with open(f"{RES}/stage_b.json","w") as f: json.dump(RESULTS,f,indent=2,default=float)
log("training temporal networks ...")
VS=slice(None)  # all validation windows
# the tree models run with their usual settings, so the networks only get a small
# grid, chosen on the validation split
ATT_GRID = [dict(d=64,  nh=4, nl=3, dr=0.2, lr=1e-3),  # width, heads, layers, dropout, learning rate
            dict(d=128, nh=8, nl=4, dr=0.1, lr=1e-3),
            dict(d=128, nh=8, nl=2, dr=0.2, lr=3e-4),
            dict(d=64,  nh=4, nl=6, dr=0.1, lr=5e-4)]
RNN_GRID = [dict(h=64,  nl=2, lr=1e-3), dict(h=128, nl=2, lr=1e-3),  # hidden size, layers, learning rate
            dict(h=128, nl=3, lr=5e-4)]
SEARCH = {}  # what each search picked

def search_att():         # train every attention setting, keep the best on validation
    best=(1e9,None,None)  # best MAE, model, setting
    for i,g in enumerate(ATT_GRID):
        torch.manual_seed(0)  # same start for every setting
        m=AttNet(d=g["d"], nh=g["nh"], nl=g["nl"], dr=g["dr"])
        m=train_seq(m, Xtr,Ytr, Xva[VS],Yva[VS], lr=g["lr"], tag=f"attention/cfg{i+1}")
        v=float(np.mean(np.abs(batched_forward(m, Xva[VS]) - Yva[VS])))  # validation MAE
        log(f"  attention cfg{i+1} {g} -> val {v:.5f}")
        if v<best[0]: best=(v,m,g)  # keep the best
    SEARCH["attention"]={"grid":ATT_GRID,"selected":best[2],"val_MAE":best[0]}
    log(f"  attention selected {best[2]} val {best[0]:.5f}")
    return best[1]

def search_rnn(kind):  # the same for LSTM and GRU
    best=(1e9,None,None)
    for i,g in enumerate(RNN_GRID):
        torch.manual_seed(0)  # same start for every setting
        m=RNNNet(kind, h=g["h"], nl=g["nl"])
        m=train_seq(m, Xtr,Ytr, Xva[VS],Yva[VS], lr=g["lr"], tag=f"{kind}/cfg{i+1}")
        v=float(np.mean(np.abs(batched_forward(m, Xva[VS]) - Yva[VS])))
        log(f"  {kind} cfg{i+1} {g} -> val {v:.5f}")
        if v<best[0]: best=(v,m,g)  # keep the best
    SEARCH[kind]={"grid":RNN_GRID,"selected":best[2],"val_MAE":best[0]}
    log(f"  {kind} selected {best[2]} val {best[0]:.5f}")
    return best[1]

TRAIN_CKPT = f"{RES}/train_ckpt.pt"  # trained sequence models are saved here
# load them if a run was stopped
_ck = torch.load(TRAIN_CKPT, weights_only=False) if os.path.exists(TRAIN_CKPT) else None
if _ck is not None:
    log(f"resuming from {TRAIN_CKPT}: sequence models restored")
    SEARCH = _ck.get("search", {})
    # settings picked by the search, or the defaults
    ga = _ck.get("cfg_att") or dict(d=64, nh=4, nl=3, dr=0.2)
    gl = _ck.get("cfg_lstm") or dict(h=64, nl=2)
    gg = _ck.get("cfg_gru") or dict(h=64, nl=2)
    # rebuild the three networks and load their weights
    att  = AttNet(d=ga["d"], nh=ga["nh"], nl=ga["nl"], dr=ga["dr"]);  att.load_state_dict(_ck["att"])
    lstm = RNNNet("lstm", h=gl["h"], nl=gl["nl"]);                    lstm.load_state_dict(_ck["lstm"])
    gru  = RNNNet("gru",  h=gg["h"], nl=gg["nl"]);                    gru.load_state_dict(_ck["gru"])
    att.eval(); lstm.eval(); gru.eval()  # prediction mode
elif LIGHT:                              # light mode: default settings, no search
    att  = train_seq(AttNet(), Xtr,Ytr, Xva[VS],Yva[VS], tag="attention")
    lstm = train_seq(RNNNet("lstm"), Xtr,Ytr, Xva[VS],Yva[VS], tag="lstm")
    gru  = train_seq(RNNNet("gru"),  Xtr,Ytr, Xva[VS],Yva[VS], tag="gru")
else:
    # full mode: small grid search for each network
    att  = search_att(); lstm = search_rnn("lstm"); gru = search_rnn("gru")

if _ck is None:  # save the networks once trained
    torch.save({"att":att.state_dict(), "lstm":lstm.state_dict(), "gru":gru.state_dict(),
                "search":SEARCH,
                "cfg_att": SEARCH.get("attention",{}).get("selected"),
                "cfg_lstm": SEARCH.get("lstm",{}).get("selected"),
                "cfg_gru": SEARCH.get("gru",{}).get("selected")}, TRAIN_CKPT)
    log("sequence models checkpointed")
att_mean, att_std = seq_predict(att, Xte, mc=40)  # attention forecast: mean and spread of 40 dropout passes
# test set forecasts of every model
pred = {"Attention (ours, temporal)": att_mean,
        "LSTM": seq_predict(lstm, Xte)[0], "GRU": seq_predict(gru, Xte)[0]}

# tree baselines work on one flat row per window
def flat(X):
    r = X[:,:,1]; s = X[:,:,5]; q = X[:,:,8]  # rain, sea level and past depth columns
    return np.column_stack([X[:,-1,:],        # the 9 values of the last hour
                            # rain: total, max, last 6 h, last 12 h
                            r.sum(1), r.max(1), r[:,-6:].sum(1), r[:,-12:].sum(1),
                            # max sea level, mean temperature, max wind, min pressure
                            s.max(1), X[:,:,0].mean(1), X[:,:,2].max(1), X[:,:,3].min(1),
                            # max past depth, mean past depth over 6 h; 10 summaries in all
                            q.max(1), q[:,-6:].mean(1)])
Ftr, Fva, Fte = flat(Xtr), flat(Xva), flat(Xte)  # flat rows for train, val, test
log("training tabular baselines ...")
# 300 trees, depth up to 14
rf = RandomForestRegressor(n_estimators=300, max_depth=14, n_jobs=-1, random_state=0).fit(Ftr, Ytr)
pred["Random Forest"] = rf.predict(Fte)
# n_jobs is fixed: XGBoost's fit with 24 outputs gives the same result for a given
# thread count but not across counts (check_xgb_repeatability.py), and the reported
# run used 16
xg = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,  # 400 trees, depth 6
                      colsample_bytree=0.8, n_jobs=16, random_state=0,
                      multi_strategy="multi_output_tree").fit(Ftr, Ytr)
pred["XGBoost"] = xg.predict(Fte)
# LightGBM: one model per lead time, 400 trees
lgbm = np.column_stack([lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                        n_jobs=-1, random_state=0, verbose=-1).fit(Ftr, Ytr[:,k]).predict(Fte)
                        for k in range(HOR)])
pred["LightGBM"] = lgbm
# persistence: the current depth for all 24 lead times
pred["Persistence"] = np.repeat(Mte[:,2:3], HOR, axis=1)
# climatology: mean training target for each lead time
pred["Climatology"] = np.tile(Ytr.mean(0), (len(Yte),1))

# ================= spatial network (PINN) =================
class ResBlock(nn.Module):  # residual block: two 3 x 3 convolutions and a skip
    def __init__(s,c):
        super().__init__(); s.c1=nn.Conv2d(c,c,3,padding=1); s.c2=nn.Conv2d(c,c,3,padding=1)
        s.n=nn.GroupNorm(8,c)  # group norm with 8 groups
    def forward(s,x): return F.silu(x + s.c2(F.silu(s.n(s.c1(x)))))

class PINN(nn.Module):  # U-Net with residual blocks: 6 inputs, 3 outputs (1, 6, 24 h), base width 32
    def __init__(s, ic=6, oc=3, b=32):
        super().__init__()
        s.inc=nn.Conv2d(ic,b,3,padding=1)  # first convolution
        s.d1=nn.Sequential(ResBlock(b), nn.Conv2d(b,b*2,3,2,1))  # down to half size
        s.d2=nn.Sequential(ResBlock(b*2), nn.Conv2d(b*2,b*4,3,2,1))  # down to a quarter
        s.mid=nn.Sequential(ResBlock(b*4), ResBlock(b*4))  # bottom of the U
        s.u2=nn.ConvTranspose2d(b*4,b*2,2,2); s.e2=ResBlock(b*2)  # back up to half size
        s.u1=nn.ConvTranspose2d(b*2,b,2,2);   s.e1=ResBlock(b)  # back to full size
        s.out=nn.Conv2d(b,oc,3,padding=1)  # one output map per lead time
    def forward(s,x):
        x0=s.inc(x); x1=s.d1(x0); x2=s.d2(x1); m=s.mid(x2)
        y=s.e2(s.u2(m)+x1); y=s.e1(s.u1(y)+x0)  # skip connections
        return F.softplus(s.out(y))             # depths stay positive

NMAN_MAP = np.load(f"{DATA}/nman.npy")                         # Manning's n map
NMAN_T = torch.tensor(float(np.median(NMAN_MAP[NMAN_MAP>0])))  # one median n for the physics term
DX=100.0; DTS=[float(h)*3600. for h in SPH]                    # cell size (m) and lead times in seconds
def grad_xy(f):                                                # central differences in x and y
    dx=(f[...,:,2:]-f[...,:,:-2])/(2*DX); dy=(f[...,2:,:]-f[...,:-2,:])/(2*DX)
    return F.pad(dx,(1,1,0,0)), F.pad(dy,(0,0,1,1))
def physics_residual(xr, yp):
    """Continuity residual. The source term is the solver's own net vertical source,
    given as an input channel, so the constraint uses the same balance as the labels."""
    zb=xr[:,0:1]; h0=xr[:,1:2]  # bed elevation and current depth
    q = xr[:,5:6]/1000./3600.   # mm/h to m/s
    tot=0.                      # sum over the three lead times
    for k,dt in enumerate(DTS):
        h=yp[:,k:k+1]; eta=h+zb                               # predicted depth and water level
        ex,ey=grad_xy(eta); mag=torch.sqrt(ex**2+ey**2+1e-3)  # water surface slope and its size
        h53=torch.clamp(h,min=0).pow(5/3)                     # h^(5/3) for Manning's formula
        nm=NMAN_T                                             # roughness
        # Manning velocity in x and y
        u=-h53/nm*ex/torch.sqrt(mag+1e-3); v=-h53/nm*ey/torch.sqrt(mag+1e-3)
        fx,_=grad_xy(h*u); _,fy=grad_xy(h*v)               # divergence of the flux h*u, h*v
        tot = tot + (((h-h0)/dt + fx + fy - q)**2).mean()  # squared residual of the mass balance
    return tot/len(DTS)                                    # mean over lead times

# trains the spatial network; lam_max = 0 gives the plain CNN ablation
def train_pinn(lam_max=1.0, epochs=12, bs=16, tag="PINN"):
    torch.manual_seed(0)  # same start for both runs
    m = PINN()
    # standardised training and validation tiles
    Xa=torch.tensor((Sxtr-smu)/ssd); Ya=torch.tensor(Sytr)
    Xb=torch.tensor((Sxva-smu)/ssd); Yb=torch.tensor(Syva)
    dl=DataLoader(TensorDataset(Xa,Ya), batch_size=bs, shuffle=True)  # batches of 16 tiles
    opt=torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=1e-4)  # AdamW, learning rate 2e-4
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)  # cosine decay
    smu_t=torch.tensor(smu); ssd_t=torch.tensor(ssd)  # to undo the scaling for the physics term
    warm=max(1,int(0.2*epochs)); best=1e9; bstate=None  # first 20% of the epochs without physics
    for e in range(epochs):
        # physics weight grows from 0 to lam_max after the warm up
        lam = 0.0 if e < warm else lam_max*min(1.,(e-warm)/max(1,epochs-warm))
        m.train()
        for x,y in dl:
            yp=m(x); ld=F.smooth_l1_loss(yp,y)  # Huber loss on the depths
            # plus the physics residual, on unscaled inputs
            loss = ld + (lam*physics_residual(x*ssd_t+smu_t, yp) if lam>0 else 0.)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step(); m.eval()
        with torch.no_grad():
            # validation loss
            v=float(np.mean([F.smooth_l1_loss(m(Xb[i:i+8]),Yb[i:i+8]).item()
                             for i in range(0,len(Xb),8)]))
        if v<best: best, bstate = v, {k:t.clone() for k,t in m.state_dict().items()}  # keep the best epoch
        log(f"  {tag} ep{e+1}/{epochs} lam={lam:.2f} val={v:.5f}")
    m.load_state_dict(bstate); return m, best

torch.set_num_threads(NT_CONV)  # more threads for the convolutional models
log(f"switching to {NT_CONV} threads for the convolutional models")
CONV_CKPT = f"{RES}/conv_ckpt.pt"  # saved spatial networks
_cc = torch.load(CONV_CKPT, weights_only=False) if os.path.exists(CONV_CKPT) else None
if _cc is not None:
    log(f"resuming from {CONV_CKPT}: spatial networks restored")
    pinn = PINN(); pinn.load_state_dict(_cc["pinn"]); pinn.eval()  # with physics
    # the same network trained without physics
    cnn_nophys = PINN(); cnn_nophys.load_state_dict(_cc["cnn"]); cnn_nophys.eval()
    pinn_val, cnn_val = _cc["pinn_val"], _cc["cnn_val"]
else:
    log("training spatial PINN (with physics) ...")
    pinn, pinn_val = train_pinn(1.0, tag="PINN")  # with physics, full weight 1
    log("training spatial CNN ablation (no physics) ...")
    cnn_nophys, cnn_val = train_pinn(0.0, tag="CNN-nophys")  # same network, physics weight 0
    torch.save({"pinn":pinn.state_dict(), "cnn":cnn_nophys.state_dict(),
                "pinn_val":pinn_val, "cnn_val":cnn_val}, CONV_CKPT)
    log("spatial networks checkpointed")

def pinn_predict(m):  # test predictions in batches of 16
    Xb=torch.tensor((Sxte-smu)/ssd); out=[]
    m.eval()
    with torch.no_grad():
        for i in range(0,len(Xb),16): out.append(m(Xb[i:i+16]).numpy())
    return np.concatenate(out)
P_pinn = pinn_predict(pinn); P_cnn = pinn_predict(cnn_nophys)  # both networks on the test tiles
P_pers = np.repeat(Sxte[:,1:2], 3, axis=1)                     # persistence: current depth at all lead times
spatial_res = {}
for name, P in [("Spatial PINN (ours)",P_pinn), ("CNN without physics (A1)",P_cnn), ("Persistence field",P_pers)]:
    row = {}
    for k,lab in enumerate([f"t+{h}h" for h in SPH]):  # t+1h, t+6h, t+24h
        o=Syte[:,k][Slte]; p=P[:,k][Slte]  # scored cells only
        row[lab]={"RMSE":rmse(o,p),"MAE":mae(o,p),"NSE":nse(o,p)}  # error and skill on the depths
        # flood extent scores at 0.15 m
        row[lab].update({("mask_"+kk):vv for kk,vv in
                         cat_scores((P[:,k]>HAZ)&Slte, (Syte[:,k]>HAZ)&Slte).items()})
    spatial_res[name]=row
    log(f"  {name}: t+1h RMSE {row['t+1h']['RMSE']:.4f} | t+24h RMSE {row['t+24h']['RMSE']:.4f} | t+24h CSI {row['t+24h']['mask_CSI']:.3f}")
RESULTS["spatial"]=spatial_res
RESULTS["spatial_val_loss"]={"PINN":pinn_val,"CNN_nophys":cnn_val}
ckpt()  # write the results so far

# ================= vision network =================
import torchvision.models as tvm  # ResNet-18 from torchvision
class FloodUNet(nn.Module):       # vision network: ResNet-18 encoder with a U-Net decoder
    def __init__(s):
        super().__init__()
        bb = tvm.resnet18(weights=None)  # no pretrained weights
        s.stem=nn.Sequential(bb.conv1,bb.bn1,bb.relu,bb.maxpool)  # first layers of the ResNet
        s.l1,s.l2,s.l3,s.l4 = bb.layer1,bb.layer2,bb.layer3,bb.layer4  # its four stages
        # decoder step: upsample, join the skip, two convolutions
        def up(i,o): return nn.Sequential(nn.ConvTranspose2d(i,o,2,2),
            nn.Conv2d(o*2,o,3,padding=1), nn.GroupNorm(8,o), nn.SiLU(),
            nn.Conv2d(o,o,3,padding=1), nn.GroupNorm(8,o), nn.SiLU())
        # 512, 256, 128, 64 and then 32 channels
        s.u3=up(512,256); s.u2=up(256,128); s.u1=up(128,64); s.u0=up(64,32)
        s.head=nn.Conv2d(32,1,1)  # one output: flood logit per pixel
    def forward(s,x):
        st=s.stem(x); c1=s.l1(st); c2=s.l2(c1); c3=s.l3(c2); c4=s.l4(c3)  # encoder
        y=s.u3[0](c4); y=s.u3[1:](torch.cat([y,c3],1))  # join stage 3
        y=s.u2[0](y);  y=s.u2[1:](torch.cat([y,c2],1))  # join stage 2
        y=s.u1[0](y);  y=s.u1[1:](torch.cat([y,c1],1))  # join stage 1
        # last step: back to full size
        y=s.u0[0](y);  y=F.interpolate(y,scale_factor=2,mode="bilinear",align_corners=False)
        y=s.u0[1:](torch.cat([y,y],1))  # no skip at this level, so the map is joined to itself
        return s.head(y)                # logits

# ImageNet mean and spread for the RGB channels
IMN_M=torch.tensor([.485,.456,.406]).view(1,3,1,1); IMN_S=torch.tensor([.229,.224,.225]).view(1,3,1,1)
def prep(X): return ((torch.tensor(X).float()/255.)-IMN_M)/IMN_S  # scale the images the same way
def dice_loss(lg,t,eps=1e-6):  # Dice loss on the flooded pixels
    p=torch.sigmoid(lg); tt=t.float().unsqueeze(1)
    inter=(p*tt).sum((2,3)); den=p.sum((2,3))+tt.sum((2,3))  # overlap and total
    return (1-(2*inter+eps)/(den+eps)).mean()

CV_CKPT = f"{RES}/cv_ckpt.pt"  # saved vision network
log("training vision U-Net ...")
torch.manual_seed(0); cv=FloodUNet()  # same start each run
_vc = torch.load(CV_CKPT, weights_only=False) if os.path.exists(CV_CKPT) else None
# batches of 12 tiles
dl=DataLoader(TensorDataset(prep(Ixtr), torch.tensor(Iytr).long()), batch_size=12, shuffle=True)
opt=torch.optim.AdamW(cv.parameters(), lr=2e-4, weight_decay=1e-4)  # AdamW, learning rate 2e-4
Xv=prep(Ixva); Yv=torch.tensor(Iyva).long(); best_iou=-1; bstate=None  # validation set; best IoU so far
for e in range(0 if _vc is not None else 12):  # 12 epochs, none if a saved network exists
    cv.train()
    for x,y in dl:
        # half cross entropy, half Dice
        lg=cv(x); loss=0.5*F.binary_cross_entropy_with_logits(lg.squeeze(1),y.float())+0.5*dice_loss(lg,y)
        opt.zero_grad(); loss.backward(); opt.step()
    cv.eval(); pr=[]
    with torch.no_grad():
        for i in range(0,len(Xv),12): pr.append(torch.sigmoid(cv(Xv[i:i+12])).squeeze(1).numpy())
    pr=np.concatenate(pr); sc=cat_scores(pr>0.5, Iyva.astype(bool))  # IoU at a 0.5 threshold
    log(f"  CV ep{e+1}/12 val IoU {sc['IoU']:.3f}")
    # keep the best epoch
    if sc["IoU"]>best_iou: best_iou, bstate = sc["IoU"], {k:t.clone() for k,t in cv.state_dict().items()}
if _vc is not None:
    # load the saved one
    cv.load_state_dict(_vc["cv"]); best_iou = _vc["val_IoU"]; log("resuming: vision network restored")
else:
    cv.load_state_dict(bstate)  # best epoch
    torch.save({"cv":cv.state_dict(), "val_IoU":float(best_iou)}, CV_CKPT)  # save it
    log("vision network checkpointed")
cv.eval()
Xt=prep(Ixte); pr=[]  # test images
with torch.no_grad():
    for i in range(0,len(Xt),12): pr.append(torch.sigmoid(cv(Xt[i:i+12])).squeeze(1).numpy())
cv_prob=np.concatenate(pr)  # flood probability per pixel
# IoU, CSI, POD and FAR on the test tiles
RESULTS["vision"]={"test":cat_scores(cv_prob>0.5, Iyte.astype(bool)), "val_IoU":float(best_iou)}
log(f"  vision test {RESULTS['vision']['test']}"); ckpt()

# ================= fusion =================
# spatial peak for each temporal sample: the network runs on the whole map, so the
# predicted peak covers the same cells as the target. Results are cached per (event, hour).
def _state_cache():  # empty cache
    return {}

def spatial_peak_for(meta_rows, cache):  # spatial network peak depth at 1, 6 and 24 h for each sample
    out=np.zeros((len(meta_rows),3),np.float32); dcache={}  # output, cache of event depths
    todo={}  # samples not yet computed, by (event, hour)
    for i,(eid,t,_) in enumerate(meta_rows[:,:3]):
        key=(int(eid),int(t))
        if key not in cache: todo.setdefault(key, []).append(i)
    keys=list(todo)
    for b in range(0, len(keys), 8):  # 8 maps at a time
        chunk=keys[b:b+8]; batch=[]
        for eid,t in chunk:
            # load each event once
            if eid not in dcache: dcache[eid]=depths_of(master[master.event_id==eid].iloc[0])
            d=dcache[eid]; tt=min(t,len(d)-1)  # clip the hour to the event
            r=master[master.event_id==eid].iloc[0]
            _a=hidx(r.start_time)+tt  # row in the weather arrays
            rain=float(WARR[_a,1]) if 0 <= _a < len(WARR) else 0.0  # rain at that hour
            qq = srcs_of(master[master.event_id==eid].iloc[0])[tt]  # source map at that hour
            # the 6 input channels for the whole map
            batch.append(np.stack([DEM, d[tt], np.full_like(DEM,rain), IMPERM, DRAIN, qq]))
        X=np.stack(batch)
        with torch.no_grad():
            Y=pinn(torch.tensor((X-smu)/ssd)).numpy()  # run the network
        for k,(eid,t) in enumerate(chunk):
            # highest predicted depth on scored land, per lead time
            cache[(eid,t)]=[float(Y[k,0][URBAN].max()), float(Y[k,1][URBAN].max()),
                            float(Y[k,2][URBAN].max())]
        if b % 400 == 0: log(f"    spatial peaks {b}/{len(keys)}")  # progress
    for i,(eid,t,_) in enumerate(meta_rows[:,:3]):  # fill the output from the cache
        out[i]=cache[(int(eid),int(t))]
    return out

# vision signal for each temporal sample: draw the map at that hour, segment it and
# take the flooded share of the scoring mask. This is the third input of the fusion.
from matplotlib.colors import LightSource  # for the shaded relief
import matplotlib.pyplot as _plt
_LS = LightSource(315, 45)  # light from the north west, 45 degrees up
# relief image, computed once
_BASE = (_LS.shade(DEM, cmap=_plt.cm.terrain, vert_exag=2)[..., :3]*255).astype(np.uint8)
# same zone colours as in the imagery dataset
_COLS = {0:(30,70,160),1:(240,210,90),2:(170,220,170),3:(200,40,40),
         4:(120,120,120),5:(70,160,70),6:(30,30,30)}
for _z,_c in _COLS.items():  # blend them into the relief
    _m = ZONE == _z; _BASE[_m] = (_BASE[_m]*0.6 + np.array(_c)*0.4).astype(np.uint8)

def render_state(flood):                       # draw the flood on the base image
    a = np.clip(flood/1.5, 0, .85)[..., None]  # water opacity grows with depth
    return (_BASE*(1-a) + np.array([50,120,240], np.float32)*a).astype(np.uint8).transpose(2,0,1)

def cv_fraction_for(meta_rows, cache):  # flooded share of scored land seen by the vision network, per sample
    out=np.zeros((len(meta_rows),1),np.float32); dcache={}
    todo={}
    for i,(eid,t,_) in enumerate(meta_rows[:,:3]):
        key=(int(eid),int(t))
        if key not in cache: todo.setdefault(key, []).append(i)
    keys=list(todo)
    for b in range(0, len(keys), 4):  # 4 images at a time
        chunk=keys[b:b+4]; batch=[]
        for eid,t in chunk:
            if eid not in dcache: dcache[eid]=depths_of(master[master.event_id==eid].iloc[0])
            d=dcache[eid]; tt=min(t,len(d)-1)
            batch.append(render_state(d[tt]))  # image of that hour
        with torch.no_grad():
            pr=torch.sigmoid(cv(prep(np.stack(batch)))).squeeze(1).numpy()  # flood probability per pixel
        for k,(eid,t) in enumerate(chunk):
            # share of scored cells above 0.5
            cache[(eid,t)]=float(((pr[k]>0.5) & URBAN).sum()/max(URBAN.sum(),1))
        if b % 200 == 0: log(f"    cv fractions {b}/{len(keys)}")  # progress
    for i,(eid,t,_) in enumerate(meta_rows[:,:3]):
        out[i,0]=cache[(int(eid),int(t))]
    return out

FEAT_CKPT = f"{RES}/fusion_feats.npz"  # saved fusion inputs
if os.path.exists(FEAT_CKPT):
    _f = np.load(FEAT_CKPT)
    SP_te, SP_va, CVF_te, CVF_va = _f["SP_te"], _f["SP_va"], _f["CVF_te"], _f["CVF_va"]
    log(f"resuming from {FEAT_CKPT}: fusion features restored")
else:
    log("computing spatial-peak features for fusion ...")
    # spatial peaks for test and validation
    _spc={}; SP_te = spatial_peak_for(Mte,_spc); SP_va = spatial_peak_for(Mva,_spc)
    log("computing vision features for fusion ...")
    # vision shares for test and validation
    _cvc={}; CVF_te = cv_fraction_for(Mte,_cvc); CVF_va = cv_fraction_for(Mva,_cvc)
    np.savez_compressed(FEAT_CKPT, SP_te=SP_te, SP_va=SP_va, CVF_te=CVF_te, CVF_va=CVF_va)  # save them
    log("fusion features checkpointed")
att_va,_ = seq_predict(att, Xva, mc=0)  # attention forecast on validation, used to fit the fusion

# fusion weights are fitted on validation
def expand_sp(sp):  # spread the 3 lead times (1, 6, 24 h) over all 24 by linear interpolation
    out=np.zeros((len(sp),HOR),np.float32)
    xs=np.array(SPH, dtype=float);  # lead times of the spatial network
    for i in range(len(sp)): out[i]=np.interp(np.arange(1,HOR+1), xs, sp[i])  # interpolate each sample
    return out
SPe_va, SPe_te = expand_sp(SP_va), expand_sp(SP_te)  # for validation and test
from sklearn.linear_model import RidgeCV             # ridge regression, penalty picked by cross validation
# fusion of the three networks: temporal forecast, spatial peak, vision flooded share
fus_w=[]  # one ridge model per lead time
for k in range(HOR):
    # inputs: attention, spatial peak, vision share, constant
    A=np.column_stack([att_va[:,k], SPe_va[:,k], CVF_va[:,0], np.ones(len(att_va))])
    r=RidgeCV(alphas=[.01,.1,1,10]).fit(A, Yva[:,k]); fus_w.append(r)  # penalty chosen from 0.01, 0.1, 1, 10
# fusion forecast on the test set
fus_te=np.column_stack([fus_w[k].predict(np.column_stack(
    [att_mean[:,k], SPe_te[:,k], CVF_te[:,0], np.ones(len(att_mean))])) for k in range(HOR)])
pred["Three-network fusion (ours)"]=np.clip(fus_te,0,None)  # no negative depths
pred["Spatial PINN only"]=SPe_te                            # spatial network alone, as a control
# control with two networks, without vision, to measure what vision adds
fus2_w=[]
for k in range(HOR):
    # inputs: attention, spatial peak, constant
    A=np.column_stack([att_va[:,k], SPe_va[:,k], np.ones(len(att_va))])
    fus2_w.append(RidgeCV(alphas=[.01,.1,1,10]).fit(A, Yva[:,k]))
fus2_te=np.column_stack([fus2_w[k].predict(np.column_stack(
    [att_mean[:,k], SPe_te[:,k], np.ones(len(att_mean))])) for k in range(HOR)])
pred["Fusion without vision (A3)"]=np.clip(fus2_te,0,None)
# weights, intercept and penalty per lead time
FUSW=[[float(x) for x in r.coef_] + [float(r.intercept_), float(r.alpha_)] for r in fus_w]

# ================= main table =================
log("scoring main comparison ...")
o_all = Yte.ravel()  # all test targets as one vector
main={}
for name,P in pred.items():
    p=np.clip(P,0,None).ravel()  # no negative depths
    # NSE, KGE, RMSE, MAE with bootstrap intervals, and the scores per lead time
    main[name]={"NSE":nse(o_all,p),"KGE":kge(o_all,p),"RMSE":rmse(o_all,p),"MAE":mae(o_all,p),
                "NSE_CI":boot_ci(o_all,p,nse),"RMSE_CI":boot_ci(o_all,p,rmse),
                "per_h":{f"t+{k+1}":{"RMSE":rmse(Yte[:,k],np.clip(P,0,None)[:,k]),
                                     "NSE":nse(Yte[:,k],np.clip(P,0,None)[:,k])} for k in range(HOR)}}
# best model that is not ours
best_base=max([k for k in main if "ours" not in k], key=lambda k: main[k]["NSE"])
ours=np.clip(pred["Three-network fusion (ours)"],0,None).ravel()  # our fusion forecast
for name,P in pred.items():
    p=np.clip(P,0,None).ravel()
    if name=="Three-network fusion (ours)": main[name]["DM_p_vs_best_baseline"]=None; continue
    st,pv = dm_test(o_all, ours, p)  # Diebold-Mariano: fusion against this model
    # Wilcoxon signed rank test on the squared errors
    w = sstats.wilcoxon((o_all-ours)**2, (o_all-p)**2).pvalue if len(o_all)>10 else float("nan")
    main[name]["DM_stat_ours_vs_this"]=st; main[name]["DM_p_ours_vs_this"]=pv
    main[name]["Wilcoxon_p"]=float(w)
RESULTS["main"]=main; RESULTS["best_baseline"]=best_base
SHORT=6  # first 6 lead times only, as a second view
main6={}
o6=Yte[:,:SHORT].ravel()  # targets for the first 6 hours
for name,P in pred.items():
    p6=np.clip(P,0,None)[:,:SHORT].ravel()
    main6[name]={"NSE":nse(o6,p6),"RMSE":rmse(o6,p6),"MAE":mae(o6,p6)}
RESULTS["main_short_horizon"]={"horizons":SHORT,"scores":main6}
log(f"  short-horizon (t+1..t+{SHORT}) ranking: " +
    ", ".join(f"{k} {v['NSE']:.4f}" for k,v in sorted(main6.items(), key=lambda kv:-kv[1]['NSE'])[:4]))
ckpt()  # save
# print the ranking by NSE
for k,v in sorted(main.items(), key=lambda kv:-kv[1]["NSE"]):
    log(f"  {k:32s} NSE {v['NSE']:+.4f}  KGE {v['KGE']:+.4f}  RMSE {v['RMSE']:.4f}")

# calibration of the attention forecast's Monte Carlo dropout spread
z=(Yte-att_mean)/np.maximum(att_std,1e-6)  # standardised error
cov95=float(np.mean(np.abs(z)<=1.96))      # share inside the 95% interval
# CRPS of a normal forecast
crps_gauss = float(np.mean(att_std*( (Yte-att_mean)/np.maximum(att_std,1e-6)*(2*sstats.norm.cdf((Yte-att_mean)/np.maximum(att_std,1e-6))-1)
              + 2*sstats.norm.pdf((Yte-att_mean)/np.maximum(att_std,1e-6)) - 1/np.sqrt(np.pi))))
# chance of passing 0.15 m, and whether it happened
ptrue=(Yte>HAZ).astype(float); pprob=1-sstats.norm.cdf((HAZ-att_mean)/np.maximum(att_std,1e-6))
brier=float(np.mean((pprob-ptrue)**2))  # Brier score
bins=np.linspace(0,1,11); ece=0.0       # 10 probability bins
for i in range(10):
    m=(pprob>=bins[i])&(pprob<bins[i+1])
    if m.sum()>0: ece += m.mean()*abs(ptrue[m].mean()-pprob[m].mean())  # expected calibration error
RESULTS["uncertainty"]={"coverage95":cov95,"CRPS":crps_gauss,"Brier":brier,"ECE":float(ece),
                        "mean_sigma":float(att_std.mean())}
log(f"  uncertainty: cov95={cov95:.3f} CRPS={crps_gauss:.4f} Brier={brier:.4f} ECE={ece:.4f}")

# ================= ablations =================
log("ablations ...") if not LIGHT else log("light mode: skipping ablations")
abl={}
if LIGHT:
    RESULTS["ablations"]=abl; ckpt()
else:
    # the full fusion as the reference row
    abl["Full stack (fusion + physics)"]={"NSE":main["Three-network fusion (ours)"]["NSE"],
                                        "RMSE":main["Three-network fusion (ours)"]["RMSE"]}
    # A1: spatial network with and without physics, field RMSE at 24 h
    abl["A1: no physics (spatial field RMSE t+24h)"]={"PINN":spatial_res["Spatial PINN (ours)"]["t+24h"]["RMSE"],
                                                      "no_physics":spatial_res["CNN without physics (A1)"]["t+24h"]["RMSE"]}
    # A3: each part alone, and the fusion without vision
    abl["A3: temporal only"]={"NSE":main["Attention (ours, temporal)"]["NSE"],"RMSE":main["Attention (ours, temporal)"]["RMSE"]}
    abl["A3: spatial only"]={"NSE":main["Spatial PINN only"]["NSE"],"RMSE":main["Spatial PINN only"]["RMSE"]}
    abl["A3: fusion without vision"]={"NSE":main["Fusion without vision (A3)"]["NSE"],
                                      "RMSE":main["Fusion without vision (A3)"]["RMSE"]}
    abl["fusion_weights_per_horizon"]=FUSW  # fusion weights per lead time
    # A5 drops one input at a time. The reference model and every reduced model use the
    # same settings, and the dropped variable's columns are removed from the inputs (not
    # set to zero), so the difference comes from that variable alone.
    log("  A5 feature drops ...")
    # same LightGBM settings as the baseline
    LGB_CFG=dict(n_estimators=400, learning_rate=0.05, num_leaves=31,
                 n_jobs=-1, random_state=0, verbose=-1)
    def lgb_fit_predict(f1, f2):  # one LightGBM per lead time
        return np.column_stack([lgb.LGBMRegressor(**LGB_CFG).fit(f1, Ytr[:,k]).predict(f2)
                                for k in range(HOR)])
    a5={}
    base_lgb = nse(Yte.ravel(), np.clip(lgbm,0,None).ravel())  # NSE of the full LightGBM baseline
    # the 9 inputs of the last hour, in column order
    names=["temp","rain","wind","pressure","humidity","sea_level","doy","hod","state"]
    # columns of flat(): the 9 last hour values, then 10 summaries built from
    # rain, sea level, temperature, wind, pressure and past depth
    AGG_OWNER=[1,1,1,1,5,0,2,3,8,8]  # variable behind each of the 10 summaries
    for j,nm in enumerate(names):    # drop each input in turn
        # keep every column except the dropped variable and its summaries
        keep=[c for c in range(9) if c != j] + \
             [9+a for a,own in enumerate(AGG_OWNER) if own != j]
        f1, f2 = flat(Xtr)[:,keep], flat(Xte)[:,keep]  # reduced inputs
        pj=lgb_fit_predict(f1,f2)  # refit
        a5[nm]=base_lgb - nse(Yte.ravel(), np.clip(pj,0,None).ravel())  # NSE lost without it
    abl["A5: NSE drop when feature removed"]=a5
    abl["A5: reference NSE"]=base_lgb
    abl["A4: uncertainty"]={"MC_dropout":RESULTS["uncertainty"]}
    RESULTS["ablations"]=abl; ckpt()
    log(f"  A5 drops: {sorted(a5.items(), key=lambda kv:-kv[1])[:3]}")

RESULTS["search"]=SEARCH  # what the searches picked
# fusion inputs and weights
RESULTS["fusion"]={"predictors":["attention","spatial_peak","cv_flooded_fraction","intercept"],
                   "per_horizon_coef_intercept_alpha":FUSW}
# sizes of the datasets
RESULTS["dataset"]={"events_total":int(len(master)),
    "events_train":int(len(split['train'])),"events_val":int(len(split['val'])),"events_test":int(len(split['test'])),
    "temporal_train":int(len(Xtr)),"temporal_val":int(len(Xva)),"temporal_test":int(len(Xte)),
    "spatial_train":int(len(Sxtr)),"spatial_test":int(len(Sxte)),
    "imagery_train":int(len(Ixtr)),"imagery_test":int(len(Ixte)),
    "flooded_pixel_fraction":float(Iytr.mean()),"crop":CROP,"window":WIN,"horizon":HOR}
# number of weights in each network
RESULTS["params"]={"attention":int(sum(p.numel() for p in att.parameters())),
                   "pinn":int(sum(p.numel() for p in pinn.parameters())),
                   "cv_unet":int(sum(p.numel() for p in cv.parameters())),
                   "lstm":int(sum(p.numel() for p in lstm.parameters())),
                   "gru":int(sum(p.numel() for p in gru.parameters()))}
RESULTS["runtime_s"]=round(time.time()-T0,1)  # run time in seconds
with open(f"{RES}/stage_b.json","w") as f: json.dump(RESULTS,f,indent=2,default=float)  # final results file
# attention and spatial network weights
torch.save({"att":att.state_dict(),"pinn":pinn.state_dict()}, f"{RES}/models.pt")
# test targets and forecasts, for the figures
np.savez_compressed(f"{RES}/preds.npz", Yte=Yte, att_mean=att_mean, att_std=att_std,
                    fusion=pred["Three-network fusion (ours)"], Mte=Mte)
log("STAGE B COMPLETE")
