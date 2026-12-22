# -*- coding: utf-8 -*-
"""Stage A: build one synthetic city and its flood record.
Makes the terrain and the land use, grows 41 years of hourly weather from one seed
day, and runs the 2D shallow water solver (WCA2D) to get the flood depths that the
models of stage B learn to forecast.

    python stage_a_generate.py 3      builds realisation 3 into data_r3/
"""
import os, json, time  # paths, the summary file, timing
import numpy as np
import pandas as pd                        # tables for the weather and the event list
from datetime import datetime, timedelta   # dates of the weather record
from scipy.ndimage import gaussian_filter  # smoothing of the terrain
from numba import njit, prange             # compiles the flood solver loop

import sys                                           # the realisation number comes from the command line
REAL = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # realisation 0 to 9 (default 0)
# each realisation gets its own seeds for terrain, land use and weather
SEED_TERRAIN, SEED_ZONE, SEED_CLIM = 42 + REAL, 7 + REAL, 2024 + REAL
# output folder next to this script: data/ for realisation 0, data_rN/ for the others
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "data" if REAL == 0 else f"data_r{REAL}")
os.makedirs(OUT, exist_ok=True)  # create it if needed
T0 = time.time()                 # start time of the run
# print a message with the time since the start
def log(m): print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)

# ---------------- settings ----------------
GRID, CELL_M = 256, 100.0  # 256 x 256 cells of 100 m, so the map is 25.6 km wide
SIM_YEARS = 41             # years of hourly weather
# latitude (degrees), mean temperature and its seasonal swing (deg C)
LAT_DEG, T_MEAN_C, T_AMPL_C = 34.0, 18.5, 8.0
# tide amplitude (m), sea level rise (mm per year), warming (deg C per year)
TIDE_AMPL_M, SLR_MM_PER_YEAR, WARMING_C_PER_YEAR = 1.2, 3.2, 0.025
# the seed day (deg C, %, hPa, m/s, mm, m): all 41 years grow from these values
INITIAL_DAY = {"date":"1990-01-01","temp_C":11.5,"humidity_pct":78.0,
               "pressure_hPa":1017.0,"wind_ms":4.2,"rain_mm":1.8,"sea_level_m":0.05}
# monthly values, January to December
# chance of rain on the day after a wet day
MONTH_PWW   = np.array([.55,.50,.45,.40,.30,.20,.10,.10,.25,.45,.55,.60])
# chance of rain on the day after a dry day
MONTH_PWD   = np.array([.20,.18,.16,.14,.10,.06,.03,.03,.08,.16,.22,.25])
# Gamma shape of the daily rain amount
MONTH_SHAPE = np.array([.95,.90,.85,.80,.70,.55,.40,.45,.65,.85,1.00,1.05])
# Gamma scale of the daily rain amount (mm)
MONTH_SCALE = np.array([8.5,8.1,6.8,6.0,4.7,3.4,2.1,2.6,4.3,7.2,9.4,10.2])
# wind scale (m/s) for the Weibull draw
MONTH_WIND  = np.array([5.5,5.7,6.,5.8,5.5,5.,4.8,4.7,4.9,5.2,5.4,5.6])
# chance of a storm day, on top of the low pressure and strong wind rule
MONTH_STORM = np.array([.088,.076,.065,.054,.032,.011,.004,.004,.022,.054,.088,.108])
# storm days use a 2.5 times larger Gamma scale; this gives the heavy tail of
# daily rain that drives flash floods in the city
STORM_DEPTH_MULT = 2.5

# land use: id, impervious fraction, drain capacity (m3/s per cell, rescaled further down)
ZONES = {"water":{"id":0,"imperm":1.00,"drain":0.00},"beach":{"id":1,"imperm":0.20,"drain":0.00},
         "residential":{"id":2,"imperm":0.55,"drain":0.05},"commercial":{"id":3,"imperm":0.85,"drain":0.20},
         "industrial":{"id":4,"imperm":0.75,"drain":0.15},"park":{"id":5,"imperm":0.15,"drain":0.02},
         "road":{"id":6,"imperm":0.95,"drain":0.30}}
# SCS curve number per zone (filled into CN, the water balance does not use it)
ZONE_CN = {0:100,1:60,2:80,3:92,4:88,5:55,6:98}
# Green-Ampt soil values per zone: Ks (mm/h), suction head (mm), moisture deficit
ZONE_GA = {0:(0.,0.,0.),1:(20.,110.,.35),2:(8.,90.,.25),3:(2.,70.,.12),
           4:(4.,80.,.18),5:(25.,120.,.40),6:(0.5,50.,.05)}
MANNING = {0:.020,1:.035,2:.040,3:.025,4:.028,5:.070,6:.016}  # Manning's n per zone

# ---------------- 1. terrain: Perlin noise over several octaves ----------------
def _perlin(grid, res, rng):  # one layer of Perlin noise with res x res random gradients
    d = grid // res           # cells per gradient square
    # random unit gradient vector at each corner
    g = rng.normal(size=(res+1, res+1, 2)); g /= np.linalg.norm(g, axis=2, keepdims=True) + 1e-9
    lin = np.tile(np.linspace(0, 1, d, endpoint=False), res)  # position inside each square, 0 to 1
    y, x = np.meshgrid(lin, lin, indexing="ij")               # the same position as 2D grids
    # gradient of each of the four corners, repeated over the cells of its square
    g00 = g[:-1,:-1].repeat(d,0).repeat(d,1); g10 = g[1:,:-1].repeat(d,0).repeat(d,1)
    g01 = g[:-1,1:].repeat(d,0).repeat(d,1);  g11 = g[1:,1:].repeat(d,0).repeat(d,1)
    # dot product of each corner gradient with the offset from that corner
    n00 = y*g00[:,:,0] + x*g00[:,:,1];        n10 = (y-1)*g10[:,:,0] + x*g10[:,:,1]
    n01 = y*g01[:,:,0] + (x-1)*g01[:,:,1];    n11 = (y-1)*g11[:,:,0] + (x-1)*g11[:,:,1]
    # smoothstep 6t^5 - 15t^4 + 10t^3, so the noise has no creases
    t = 6*y**5 - 15*y**4 + 10*y**3; s = 6*x**5 - 15*x**4 + 10*x**3
    a = n00 + t*(n10-n00); b = n01 + t*(n11-n01)  # blend along y
    return np.sqrt(2)*(a + s*(b-a))               # then along x; sqrt(2) keeps the values close to -1..1

# several Perlin layers, each twice as fine and half as strong
def fractal_noise(grid=GRID, octaves=5, persistence=0.5, seed=42):
    rng = np.random.default_rng(seed)  # own generator, so the terrain depends only on its seed
    # the first layer has 4 x 4 gradient squares
    noise = np.zeros((grid, grid)); amp = 1.0; maxamp = 0.0; res = 4
    for _ in range(octaves):                    # one octave at a time
        noise += amp * _perlin(grid, res, rng)  # add this layer
        # total weight so far; the next layer is half as strong and twice as fine
        maxamp += amp; amp *= persistence; res *= 2
        if grid // res < 1: break  # stop once a square would be smaller than a cell
    return noise / maxamp          # scale back by the total weight

# elevation in m: noise plus a slope rising inland, up to about 80 m
def make_terrain(seed=42, max_elev=80.0):
    n = fractal_noise(seed=seed); n = (n - n.min())/(n.max()-n.min())  # rescale the noise to 0..1
    coords = np.linspace(0, 1, GRID, dtype=np.float32)  # 0 on the sea side (first row), 1 inland
    grad = np.tile((coords**1.3)[:, None], (1, GRID))  # slope that gets steeper inland
    dem = max_elev*(0.4*n + 0.6*grad)  # 40% noise, 60% slope
    dem = gaussian_filter(dem, sigma=1.5)  # smooth out small bumps
    dem = dem - np.percentile(dem, 4.0)  # shift down so the lowest 4% of cells end up at or below 0 m
    return np.clip(dem, 0.0, None).astype(np.float32)  # nothing below 0 m, as float32

def zone_city(dem, seed=7):                              # land use map, one zone id per cell
    rng = np.random.default_rng(seed); G = dem.shape[0]  # own generator for the zones
    z = np.full((G, G), 2, np.int8)                      # start with everything residential
    z[dem <= 0.5] = 0; z[(dem > 0.5) & (dem < 2.5)] = 1  # sea below 0.5 m, beach from 0.5 to 2.5 m
    yy, xx = np.ogrid[:G, :G]                            # row and column index grids
    # city centre: circle with a radius of 10% of the map
    core = ((yy-int(G*.40))**2 + (xx-int(G*.50))**2) <= (G*.10)**2
    z[core & (dem > 2.5) & (dem < 30)] = 3  # commercial, only between 2.5 and 30 m
    ind = ((yy-int(G*.18))**2 + (xx-int(G*.18))**2) <= (G*.07)**2  # industry: smaller circle near one corner
    z[ind & (dem > 2.5) & (dem < 15)] = 4  # industrial, only between 2.5 and 15 m
    for _ in range(8):  # eight parks at random places
        py, px = rng.integers(0, G, 2); r = rng.integers(8, 18)  # park centre and radius (8 to 17 cells)
        z[(((yy-py)**2 + (xx-px)**2) <= r**2) & (z == 2)] = 5  # parks only replace residential cells
    for k in range(8, G, 16):  # a road every 16 cells in both directions
        z[k, dem[k,:] > 0.5] = 6; z[dem[:,k] > 0.5, k] = 6  # roads only on land
    return z

log("generating terrain + city ...")
DEM = make_terrain(seed=SEED_TERRAIN)                    # elevation (m)
ZONE = zone_city(DEM, seed=SEED_ZONE)                    # land use
IMPERM = np.zeros_like(DEM); DRAIN = np.zeros_like(DEM)  # impervious fraction and drain capacity maps
# copy the zone values onto the maps
for info in ZONES.values():
    m = ZONE == info["id"]; IMPERM[m] = info["imperm"]; DRAIN[m] = info["drain"]
# curve number, Green-Ampt Ks, suction head times deficit, Manning's n
CN = np.zeros_like(DEM); KS = np.zeros_like(DEM); PSIDT = np.zeros_like(DEM); NMAN = np.zeros_like(DEM)
for zid, v in ZONE_CN.items():   CN[ZONE == zid] = v  # curve number
# Green-Ampt values
for zid,(k,psi,dt) in ZONE_GA.items():
    m = ZONE == zid; KS[m] = k; PSIDT[m] = psi*dt
for zid, v in MANNING.items():   NMAN[ZONE == zid] = v  # Manning's n
CELL_AREA = CELL_M*CELL_M                               # m2 per cell
D_DESIGN = 7.0                                          # drain capacity of the best drained cells, mm/h
cur_max = DRAIN.max()*3600.0*1000.0/CELL_AREA           # current best drain rate in mm/h
# rescale so the best drained cells take 7 mm/h
if cur_max > 0: DRAIN = (DRAIN*(D_DESIGN/cur_max)).astype(np.float32)
log(f"DEM {DEM.min():.1f}-{DEM.max():.1f} m | sea cells {(ZONE==0).sum()} | "
    f"drain max {DRAIN.max()*3600*1000/CELL_AREA:.1f} mm/h")

# ---------------- 2. weather: 41 years hourly from one seed day ----------------
# daily values first, then spread over the hours
def simulate_weather(init, n_years=SIM_YEARS, seed=SEED_CLIM):
    rng = np.random.default_rng(seed)  # weather generator, seeded per realisation
    start = datetime.fromisoformat(init["date"]); n_days = n_years*365  # 41 x 365 days from the seed date
    dT = np.zeros(n_days); dR = np.zeros(n_days); dW = np.zeros(n_days)  # daily temperature, rain and wind
    # daily pressure, humidity and sea level
    dP = np.zeros(n_days); dRH = np.zeros(n_days); dEta = np.zeros(n_days)
    wet = np.zeros(n_days, bool); storm = np.zeros(n_days, bool)  # wet day and storm day flags
    dT[0], dR[0], dW[0] = init["temp_C"], init["rain_mm"], init["wind_ms"]  # day 0 is the seed day
    dP[0], dRH[0], dEta[0] = init["pressure_hPa"], init["humidity_pct"], init["sea_level_m"]
    wet[0] = init["rain_mm"] > 0.5  # the seed day is wet if it rained more than 0.5 mm
    # day to day memory and noise size: temperature (deg C), humidity (%), pressure (hPa)
    rT, sT = .72, 3.0; rRH, sRH = .80, 8.0; rP, sP = .65, 7.0
    for d in range(1, n_days):  # one day at a time
        # date, day of year, month index (0 = January)
        date = start + timedelta(days=d); doy = date.timetuple().tm_yday; m = date.month-1
        ye = d/365.0  # years since the start, for the trends
        # seasonal mean temperature today: warmest around day 200, plus the warming
        Ts  = T_MEAN_C + T_AMPL_C*np.cos(2*np.pi*(doy-200)/365) + WARMING_C_PER_YEAR*ye
        # the same for yesterday
        Tsp = T_MEAN_C + T_AMPL_C*np.cos(2*np.pi*((doy-1)-200)/365) + WARMING_C_PER_YEAR*(d-1)/365.
        # today = seasonal mean + part of yesterday's anomaly + noise
        dT[d] = Ts + rT*(dT[d-1]-Tsp) + sT*np.sqrt(1-rT**2)*rng.standard_normal()
        # wind and pressure come first, because they decide whether today is a storm day
        # and how heavy the rain gets
        dW[d] = MONTH_WIND[m]*rng.weibull(2.0)  # wind (m/s): Weibull with shape 2, scaled by the month
        # pressure (hPa): AR(1) around 1013.25
        dP[d] = 1013.25 + rP*(dP[d-1]-1013.25) + sP*np.sqrt(1-rP**2)*rng.standard_normal()
        # storm: below 1003 hPa with wind over 10 m/s, or by the monthly chance
        storm[d] = ((dP[d] < 1003) and (dW[d] > 10)) or (rng.random() < MONTH_STORM[m])
        # rain today or not, depending on yesterday (Markov chain)
        wet[d] = rng.random() < (MONTH_PWW[m] if wet[d-1] else MONTH_PWD[m])
        if wet[d]:  # rain amount only on wet days
            # Gamma scale: grows 0.5% a year, 2.5 times larger on storm days
            sc = MONTH_SCALE[m]*(1+0.005*ye)*(STORM_DEPTH_MULT if storm[d] else 1.0)
            dR[d] = rng.gamma(MONTH_SHAPE[m], sc)  # daily rain (mm)
        tRH = 55 + 25*(1-np.exp(-dR[d]/5))         # target humidity: 55% when dry, up to 80% with heavy rain
        # humidity (%): AR(1) toward the target, kept in 15..100
        dRH[d] = np.clip(tRH + rRH*(dRH[d-1]-tRH) + sRH*np.sqrt(1-rRH**2)*rng.standard_normal(), 15, 100)
        # storm surge (m): Gumbel, larger on storm days
        surge = rng.gumbel(0.4, 0.25) if storm[d] else rng.gumbel(0.0, 0.05)
        dEta[d] = SLR_MM_PER_YEAR*ye/1000.0 + surge  # sea level rise plus surge; the tide is added hourly
    n_h = n_days*24                                  # number of hours
    # the daily temperature range is wide on dry, clear days and narrow on wet, cloudy
    # days; the Hargreaves formula below picks this up
    amp_d = np.where(wet, 3.0, 6.0)  # half of the daily range: 3 deg C wet, 6 deg C dry
    # hourly temperature: daily mean plus a sine wave, warmest at 15:00
    hT = np.repeat(dT,24) + np.repeat(amp_d,24)*np.sin(2*np.pi*(np.tile(np.arange(24),n_days)-9)/24)
    hW = np.repeat(dW,24)*(0.7+0.3*rng.random(n_h))   # hourly wind: 70 to 100% of the daily value
    hP = np.repeat(dP,24) + rng.standard_normal(n_h)  # hourly pressure: daily value plus noise (1 hPa)
    # humidity falls as the air warms during the day
    hRH = np.clip(np.repeat(dRH,24) - 0.4*(hT-np.repeat(dT,24))*3.0, 10, 100)
    tt = np.arange(n_h)  # hour index
    # add the tide: 12.42 h period, 1.2 m amplitude
    hEta = np.repeat(dEta,24) + TIDE_AMPL_M*np.cos(2*np.pi/12.42*tt)
    hR = np.zeros(n_h)                    # hourly rain, filled below
    widx = np.nonzero(dR > 0)[0]          # days with rain
    peaks = rng.integers(0,24,widx.size)  # random hour of the rain peak
    # storm rain falls as a short burst (0.6 to 1.6 h wide), other rain over 2 to 6 h
    sig = np.where(storm[widx], rng.uniform(0.6,1.6,widx.size), rng.uniform(2,6,widx.size))
    hrs = np.arange(24)          # hours of the day
    for j,d in enumerate(widx):  # share each day's rain over its hours
        # bell curve around the peak hour, sums to 1
        w = np.exp(-0.5*((hrs-peaks[j])/sig[j])**2); w /= w.sum()
        hR[d*24:(d+1)*24] = dR[d]*w  # hourly rain for that day
    # --- Hargreaves reference evapotranspiration (FAO-56 extraterrestrial radiation) ---
    # day of year for every day
    doy = np.array([(start + timedelta(days=int(d))).timetuple().tm_yday for d in range(n_days)])
    phi = np.deg2rad(LAT_DEG)  # latitude in radians
    dr = 1.0 + 0.033*np.cos(2*np.pi*doy/365.0)                 # inverse earth-sun distance
    dec = 0.409*np.sin(2*np.pi*doy/365.0 - 1.39)               # solar declination
    ws = np.arccos(np.clip(-np.tan(phi)*np.tan(dec), -1.0, 1.0))   # sunset hour angle
    # radiation at the top of the atmosphere (MJ/m2/day); 0.0820 is the solar constant in MJ/m2/min
    Ra_MJ = (24*60/np.pi)*0.0820*dr*(ws*np.sin(phi)*np.sin(dec)
                                     + np.cos(phi)*np.cos(dec)*np.sin(ws))
    Ra = Ra_MJ/2.45  # MJ/m2/day to mm/day of evaporated water
    Tmax = dT + amp_d; Tmin = dT - amp_d  # daily max and min temperature
    ET0_day = 0.0023*Ra*(dT + 17.8)*np.sqrt(np.maximum(Tmax - Tmin, 0.0))  # Hargreaves formula, mm/day
    ET0_day = np.clip(ET0_day, 0.0, None)  # no negative values
    # spread the daily total over the daylight hours as a half-sine
    hrs = np.arange(24)                                     # hours of the day
    shape = np.clip(np.sin(np.pi*(hrs - 6)/12.0), 0, None)  # zero before 06:00 and after 18:00
    shape = shape/shape.sum()                               # weights sum to 1
    hET = (ET0_day[:, None]*shape[None, :]).ravel()         # hourly ET0 (mm/h)

    idx = pd.date_range(start, periods=n_h, freq="h")  # hourly time stamps
    # all hourly variables in one table, as float32 to save space
    df = pd.DataFrame({"temp_C":hT,"rain_mm":hR,"wind_ms":hW,"pressure_hPa":hP,
                       "humidity_pct":hRH,"sea_level_m":hEta,
                       "et0_mmh":hET}, index=idx).astype(np.float32)
    df.index.name = "datetime"
    return df, wet, storm  # also the daily wet and storm flags

log(f"simulating {SIM_YEARS} years of hourly weather ...")
weather, is_wet, is_storm = simulate_weather(INITIAL_DAY)  # run the weather generator
daily_rain = weather["rain_mm"].resample("D").sum()        # daily rain totals, for the summary
log(f"weather {weather.shape} | {weather.index[0].date()} -> {weather.index[-1].date()} | "
    f"wet days {is_wet.sum():,} ({100*is_wet.mean():.1f}%) | storms {is_storm.sum():,} | "
    f"mean annual rain {daily_rain.sum()/SIM_YEARS:.0f} mm | max 24h {daily_rain.max():.1f} mm")

# ---------------- 3. WCA2D shallow-water solver ----------------
@njit(cache=True, fastmath=True)  # compiled with numba: this loop is the slow part
def flood_step(h, zb, nman, relax, dx, dt):
    """Weighted cellular-automata step (Guidolin et al. 2016).

    The volume leaving a cell is set by Manning's law evaluated toward the
    steepest downhill neighbour and then scaled by that neighbour's weight,
    so surface roughness controls the routing speed. The relaxation cap and
    the available-depth cap preserve unconditional stability and mass.
    """
    H, W = h.shape; dh = np.zeros_like(h)  # change of depth in each cell
    for i in range(1, H-1):                # skip the border cells
        for j in range(1, W-1):
            hc = h[i,j]              # water depth here (m)
            if hc <= 1e-6: continue  # dry cell, nothing to move
            eta = hc + zb[i,j]       # water surface level
            # drop in water level toward north and south
            dn = eta-(h[i-1,j]+zb[i-1,j]); ds = eta-(h[i+1,j]+zb[i+1,j])
            de = eta-(h[i,j+1]+zb[i,j+1]); dw = eta-(h[i,j-1]+zb[i,j-1])  # and toward east and west
            tot = 0.0; dmax = 0.0  # sum of the positive drops, and the largest one
            if dn > 0:  # only lower neighbours take water
                tot += dn
                if dn > dmax: dmax = dn
            if ds > 0:
                tot += ds
                if ds > dmax: dmax = ds
            if de > 0:
                tot += de
                if de > dmax: dmax = de
            if dw > 0:
                tot += dw
                if dw > dmax: dmax = dw
            if tot <= 0.0: continue  # no lower neighbour, the water stays
            # Manning discharge toward the steepest neighbour, as an equivalent depth
            n = nman[i,j]  # roughness of this cell
            if n <= 0.0: n = 0.03  # default if a cell has no roughness
            slope = dmax/dx  # water surface slope toward the steepest neighbour
            v = (hc**(2.0/3.0))*np.sqrt(slope)/n  # flow speed from Manning's formula (m/s)
            i_max = v*hc*dt/dx  # depth that can leave toward that neighbour in one sub-step (m)
            wmax = dmax/tot  # share of the steepest neighbour
            move = i_max/wmax  # total depth to move so the steepest neighbour gets i_max
            cap = relax*tot  # relaxation limit, keeps the scheme stable
            if move > cap: move = cap
            if move > hc: move = hc  # never more than the water in the cell
            if move <= 0.0: continue
            if dn > 0: dh[i-1,j] += move*dn/tot  # share the water among the lower neighbours by their drop
            if ds > 0: dh[i+1,j] += move*ds/tot
            if de > 0: dh[i,j+1] += move*de/tot
            if dw > 0: dh[i,j-1] += move*dw/tot
            dh[i,j] -= move  # and take it out of this cell
    return dh

ROUTE_STEPS, RELAX = 30, 0.22      # 30 routing sub-steps per hour, relaxation 0.22
ROUTE_DT = 3600.0/ROUTE_STEPS      # 120 s per sub-step
PONDING_M, HAZARD_M = 0.001, 0.15  # 1 mm counts as ponding; 0.15 m is the hazard depth for an event
# floods are scored only on developed land above the highest still water level of
# the record, so the sea alone can never flood a scored cell
MAX_ETA = None  # set once the weather is known

def water_balance_step(depth_mm, Fc, rain, et0, drain_mmh, want_src=False):
    """One hour of the per-cell vertical water balance, in millimetres.

    Rain lands on every cell. Water on the pervious fraction, together with any
    water already ponded, may infiltrate at the Green-Ampt rate; the impervious
    fraction cannot infiltrate. Drainage and evapotranspiration then remove
    water. The sea enters as a fixed-head boundary in the routing, not here.
    """
    # water that could soak in: rain on the pervious part plus what is ponded
    avail_inf = rain*(1.0 - IMPERM) + depth_mm
    # Green-Ampt rate, applied on the pervious share of the cell only
    frate = np.where(KS > 0, KS*(1.0 + PSIDT/np.maximum(Fc, 0.1)), 0.0)*(1.0 - IMPERM)
    infil = np.minimum(frate, np.maximum(avail_inf, 0.0))  # limited by the water available
    Fc = Fc + infil                                        # cumulative infiltration (mm)
    # evaporation, at most the water left on the surface
    et = np.minimum(et0, np.maximum(depth_mm + rain - infil, 0.0))
    src = rain - infil - drain_mmh - et      # net vertical source this hour (mm)
    depth_mm = depth_mm + src                # update the surface depth
    np.maximum(depth_mm, 0.0, out=depth_mm)  # no negative depths
    # the soil store dries back between storms at a fraction of the reference rate
    Fc = np.maximum(Fc - 0.35*et0, 0.0)
    # the source maps are only needed for the event runs
    return (depth_mm, Fc, src) if want_src else (depth_mm, Fc)


def scan_for_floods(w):  # fast pass over the whole record, no routing, to find hours with ponding
    # hourly rain and sea level
    R = w["rain_mm"].values.astype(np.float32); E = w["sea_level_m"].values.astype(np.float32)
    ET = w["et0_mmh"].values.astype(np.float32)  # hourly ET0
    # surface water and soil store start empty
    n = len(R); depth = np.zeros_like(DEM); Fc = np.zeros_like(DEM)
    sea = DEM <= 0.0; drain_mmh = DRAIN*3600.0*1000.0/CELL_AREA  # sea cells; drain capacity in mm/h
    peak = np.zeros(n, np.float32)  # highest depth on scored land, every hour
    for t in range(n):
        if t % 50000 == 0: log(f"   scan {t:,}/{n:,}")  # progress message
        rain = R[t]
        # dry hour and nothing on the ground: only the soil dries
        if rain < 0.05 and depth.max() < 1e-4:
            Fc = np.maximum(Fc - 0.35*ET[t], 0.0); continue
        depth, Fc = water_balance_step(depth, Fc, rain, ET[t], drain_mmh)  # one hour of the water balance
        depth[sea] = 0.0  # the sea is left to the solver
        # only scored cells count, so the tide on low ground can't open an event window
        peak[t] = depth[SCORE].max() if SCORE.any() else 0.0
    peak /= 1000.0                 # mm to m
    return peak > PONDING_M, peak  # hours with more than 1 mm of ponding

# scoring mask: developed land above the highest still water level, so neither the
# tide nor a surge alone can flood a scored cell
MAX_ETA = float(weather["sea_level_m"].max())        # highest hourly sea level of the record (m)
SCORE = (ZONE >= 2) & (DEM > MAX_ETA)                # zones 2 to 6 above that level
np.save(os.path.join(OUT, "score_mask.npy"), SCORE)  # saved for stage B
log(f"max still-water level {MAX_ETA:.2f} m | scoring cells {int(SCORE.sum()):,} "
    f"of {SCORE.size:,} ({100*SCORE.mean():.1f}%)")

log("continuous water balance over the full record ...")
pond_hours, peak_series = scan_for_floods(weather)  # ponding flag and peak depth for every hour
log(f"ponding hours {int(pond_hours.sum()):,}")

# joins ponding hours into event windows: 72 h of padding on each side, gaps of up to
# 6 dry hours allowed inside an event, at least 2 h long, at most 240 h
def group_events(flags, peak, w, pad=72, max_gap=6, min_dur=2, max_len=240):
    n = len(flags); E = w["sea_level_m"].values; R = w["rain_mm"].values  # sea level and rain as arrays
    R24 = np.convolve(R, np.ones(24), "same")  # 24 h rain total around each hour
    emu, esd = E.mean(), E.std()+1e-6  # mean and spread of the sea level
    # 95th percentile of the 24 h rain on wet hours
    wetr = R24[R24 > 0]; rhi = np.percentile(wetr, 95) if wetr.size else 1e9
    ev = []; t = 0  # events found so far, current hour
    while t < n:
        if not flags[t]: t += 1; continue      # skip hours without ponding
        start = t; last = t; gap = 0; cur = t  # an event starts here
        # extend it until the gap is too long or it reaches 240 h
        while cur < n and gap <= max_gap and (cur - start) < max_len:
            if flags[cur]: last = cur; gap = 0  # still ponding, reset the gap
            else: gap += 1                      # a dry hour
            cur += 1
        if last-start+1 >= min_dur:                          # keep only events of 2 h or more
            w0 = max(0, start-pad); w1 = min(n, last+pad+1)  # window with the padding
            pk = start + int(np.argmax(peak[start:last+1]))  # hour of the highest ponding
            # cause: surge if the sea is more than 2 standard deviations above its mean, intense
            # rain if the 24 h total is in the top 5%, otherwise prolonged rain
            cause = ("coastal_surge" if E[pk] > emu+2*esd else
                     "intense_rain" if R24[pk] > rhi else "prolonged_rain")
            ev.append((int(w0), int(w1), float(peak[pk]), cause))  # start, end, peak ponding (m), cause
        t = cur  # carry on after this event
    return ev

events = group_events(pond_hours, peak_series, weather)  # candidate windows
log(f"candidate windows: {len(events)}")

def simulate_event(ev, w):  # full 2D run over one event window
    # first and last hour, and the weather inside the window
    t0, t1 = ev[0], ev[1]; W = w.iloc[t0:t1]; hours = len(W)
    # surface depth (mm), soil store, sea cells
    depth_mm = np.zeros_like(DEM); Fst = np.zeros_like(DEM); sea = DEM <= 0.0
    stack = np.zeros((hours, GRID, GRID), np.float32)    # depth map every hour (m)
    srcs  = np.zeros((hours, GRID, GRID), np.float32)    # net source map every hour (mm)
    rain_a = W["rain_mm"].values.astype(np.float32)      # rain
    sea_a  = W["sea_level_m"].values.astype(np.float32)  # sea level
    et_a   = W["et0_mmh"].values.astype(np.float32)      # ET0
    drain_mmh = DRAIN*3600.0*1000.0/CELL_AREA            # drain capacity in mm/h
    for k in range(hours):                               # one hour at a time
        # vertical water balance first
        depth_mm, Fst, src = water_balance_step(depth_mm, Fst, rain_a[k], et_a[k],
                                               drain_mmh, want_src=True)
        srcs[k] = src  # stage B uses the source maps
        h = depth_mm/1000.0  # mm to m
        slv = sea_a[k]  # sea level this hour
        h[sea] = np.maximum(0.0, slv-DEM[sea])  # sea cells take the sea level (fixed head)
        for _ in range(ROUTE_STEPS):  # 30 routing sub-steps
            h = h + flood_step(h, DEM, NMAN, RELAX, CELL_M, ROUTE_DT)  # move the water
            np.maximum(h, 0.0, out=h)  # no negative depths
            h[sea] = np.maximum(0.0, slv-DEM[sea])  # reset the sea after each sub-step
        depth_mm = h*1000.0  # back to mm for the next hour
        st = h.copy(); st[sea] = 0.0  # depth map without the sea
        stack[k] = st
    return stack, srcs, W.index

EVDIR = os.path.join(OUT, "events"); os.makedirs(EVDIR, exist_ok=True)  # one file per event
# clear event files left from an earlier run
for f in os.listdir(EVDIR):
    if f.endswith(".npz"): os.remove(os.path.join(EVDIR, f))

log(f"running the full 2D solver on {len(events)} candidate windows ...")
master = []; real_id = 0  # event table rows, id of the next kept event
for k, ev in enumerate(events):
    depths, srcs, tidx = simulate_event(ev, weather)  # run the solver
    # peak depth on scored land, every hour
    scored = np.max(depths, axis=(1,2), where=SCORE[None], initial=0.0)
    pmax = float(scored.max())  # deepest point of the event (m)
    if pmax < HAZARD_M:         # under 0.15 m: not a flood, drop it
        continue
    peak_t = int(np.argmax(scored))  # hour of the peak
    # cells above 0.15 m for at least 2 hours
    flooded = int((((depths > HAZARD_M).sum(axis=0) >= 2) & SCORE).sum())
    fn = f"event_{real_id:04d}.npz"  # file name
    # saved as float16 to keep the files small
    np.savez_compressed(os.path.join(EVDIR, fn), depths=depths.astype(np.float16),
                        srcs=srcs.astype(np.float16),
                        start_time=str(tidx[0]), end_time=str(tidx[-1]))
    # one row of the event table
    master.append({"event_id":real_id,"start_time":str(tidx[0]),"end_time":str(tidx[-1]),
                   "trigger":ev[3],"score":ev[2],"peak_hour":peak_t,"peak_depth":pmax,
                   "flooded_cells":flooded,"file":fn})
    real_id += 1  # next id
    if real_id % 10 == 0: log(f"  ... {real_id} real events after {k+1}/{len(events)} windows")

df = pd.DataFrame(master, columns=["event_id","start_time","end_time","trigger","score",  # event table
                                   "peak_hour","peak_depth","flooded_cells","file"])
df.to_csv(os.path.join(OUT, "flood_events.csv"), index=False)  # saved as flood_events.csv
log(f"REAL EVENTS: {len(df)} of {len(events)} windows reached the {HAZARD_M} m hazard depth")
if len(df):
    log(f"  peak depth  min/med/max = {df.peak_depth.min():.2f}/{df.peak_depth.median():.2f}/{df.peak_depth.max():.2f} m")
    log(f"  triggers: {df.trigger.value_counts().to_dict()}")

# maps and the hourly peak series, for stage B and the figures
np.save(os.path.join(OUT,"dem.npy"), DEM); np.save(os.path.join(OUT,"zone.npy"), ZONE)
np.save(os.path.join(OUT,"imperm.npy"), IMPERM); np.save(os.path.join(OUT,"drain.npy"), DRAIN)
np.save(os.path.join(OUT,"nman.npy"), NMAN); np.save(os.path.join(OUT,"peak_series.npy"), peak_series)
weather.to_parquet(os.path.join(OUT,"weather.parquet"))  # the full hourly weather

daily = pd.DataFrame(index=weather.index.normalize().unique())  # daily summary table
daily["rain_total_mm"] = weather["rain_mm"].resample("D").sum().values  # daily rain (mm)
daily["rain_max_mmh"]  = weather["rain_mm"].resample("D").max().values  # highest hourly rain (mm/h)
daily["temp_mean_C"]   = weather["temp_C"].resample("D").mean().values  # mean temperature (deg C)
daily["temp_max_C"]    = weather["temp_C"].resample("D").max().values  # max temperature
daily["temp_min_C"]    = weather["temp_C"].resample("D").min().values  # min temperature
daily["wind_max_ms"]   = weather["wind_ms"].resample("D").max().values  # strongest hourly wind (m/s)
daily["pressure_min_hPa"] = weather["pressure_hPa"].resample("D").min().values  # lowest pressure (hPa)
daily["humidity_mean_pct"] = weather["humidity_pct"].resample("D").mean().values  # mean humidity (%)
daily["sea_level_max_m"] = weather["sea_level_m"].resample("D").max().values  # highest sea level (m)
daily["event_id"] = -1  # -1 = no flood that day
for _, r in df.iterrows():  # mark the days each event covers
    m = (daily.index >= pd.Timestamp(r.start_time).normalize()) & (daily.index <= pd.Timestamp(r.end_time).normalize())
    daily.loc[m, "event_id"] = int(r.event_id)
daily.index.name = "date"
daily.to_parquet(os.path.join(OUT,"daily.parquet"))

# summary of this realisation, written to stage_a_stats.json
stats = {"realisation":REAL,"grid":GRID,"cell_m":CELL_M,"sim_years":SIM_YEARS,"n_hours":int(len(weather)),
         "wet_days":int(is_wet.sum()),"storm_days":int(is_storm.sum()),
         "mean_annual_rain_mm":float(daily_rain.sum()/SIM_YEARS),
         "max_24h_rain_mm":float(daily_rain.max()),
         "dem_min":float(DEM.min()),"dem_max":float(DEM.max()),
         "sea_cells":int((ZONE==0).sum()),
         "max_still_water_m":MAX_ETA,
         "score_cells":int(SCORE.sum()),
         "ponding_hours":int(pond_hours.sum()),"candidate_windows":len(events),
         "real_events":int(len(df)),
         "mean_annual_et0_mm":float(weather["et0_mmh"].sum()/SIM_YEARS),
         "flood_days":int((daily.event_id>=0).sum()),"total_days":int(len(daily)),
         "zone_counts":{k:int((ZONE==v["id"]).sum()) for k,v in ZONES.items()},
         "runtime_s":round(time.time()-T0,1)}
with open(os.path.join(OUT,"stage_a_stats.json"),"w") as f: json.dump(stats, f, indent=2)
log("STAGE A COMPLETE"); log(json.dumps(stats, indent=2))
