"""Train, cross-validate and export the New Year snow model.

  python download_training.py CACHE ; python verify_forecast.py CACHE ; python train.py CACHE

Writes model.json, climatology.json and validation.json next to this file.

Two questions, two targets, two models:
  GROUND  is there snow on the ground at midnight?   target: IMS satellite map, 914 province/district centres, 22 winters
  FALL    is snow seen falling on the day?           target: weather reports of 113 stations (GSOD), 35 winters
Both are penalised logistic regressions on weather variables ("perfect prognosis"): learned on ERA5, then fed
(a) 36 past winters of ERA5 -> climatology, (b) 50 ECMWF ensemble members -> this year's chance.
"""
import json, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import features as F

HERE = os.path.dirname(os.path.abspath(__file__))
C = sys.argv[1] + "/"
W0, NW, TAU = 1990, 36, 0.7                # first winter, number of winters, prior s.d. of the place effect
G0 = 2004 - W0                             # first winter with the satellite map
rng = np.random.default_rng(2026)
brier = lambda p, y: float(np.mean((np.asarray(p) - y) ** 2))
r3 = lambda x: round(float(x), 3)

# ---------------------------------------------------------------- ERA5 -> daily fields, day index 0 = 26 December
L = lambda v: np.load(C + f"era_{v}.npz")["x"]
oro = np.load(C + "era_orog.npy"); ny, nx = oro.shape
day_sum = lambda a: a.reshape(NW, 10, 24, ny, nx).sum(2) * 1000
SF, TP = day_sum(L("snowfall")), day_sum(L("total_precipitation"))
t2 = L("2m_temperature").reshape(NW, 41, ny, nx) - 273.15
T = np.stack([t2[:, 4 * d + 1:4 * d + 5].mean(1) for d in range(10)], 1)
SD = L("snow_depth").reshape(NW, 11, ny, nx) * 1000
CC = L("total_cloud_cover").reshape(NW, 7, 3, ny, nx)[:, :, :2].mean(2)       # 06 and 12 UTC, as in the live forecast
D = range(3, 10)                                                               # 29 Dec ... 4 Jan; 1 January is number 3


def tables(lat, lon, elev):
    I = lambda a: F.interp(a, lat, lon)
    dz = I(oro) - elev; sf, tp, t, sd = I(SF), I(TP), I(T), I(SD)
    fall = F.x_fall(sf[:, 3:10], tp[:, 3:10], t[:, 3:10], dz, elev)
    ground = F.x_ground(sd[:, 3:10], sf[:, 2:9], np.stack([sf[:, d - 3:d].sum(1) for d in D], 1), t[:, 2:9], dz, elev)
    return fall, ground, I(CC), sd[:, 3:10], sf[:, 3:10]


P = F.places(C + "TR.txt"); N = len(P); cen = np.where(P.centre)[0]
XF, XG, CLOUD, SDp, _ = tables(P.lat.values, P.lon.values, P.elev.values)

# ---------------------------------------------------------------- satellite target
q = np.load(C + "ims.npz"); k = np.cos(np.radians(39))
land = np.isin(q["x"], (2, 4)).all(0); rr, cc = np.where(land)
dist, near = cKDTree(np.c_[q["lat"][rr, cc], q["lon"][rr, cc] * k]).query(np.c_[P.lat, P.lon * k])
rr, cc = rr[near], cc[near]
Y = (q["x"][:, rr, cc] == 4).reshape(22, 7, N).astype(int)

LR = lambda: LogisticRegression(C=1, max_iter=500)
xg = XG[G0:].reshape(-1, XG.shape[-1]); yg = Y.ravel()
wg = np.repeat(np.arange(22), 7 * N); pg = np.tile(np.arange(N), 22 * 7); prov = P.plate.values[pg]
mg, sg = xg.mean(0), xg.std(0); zg = (xg - mg) / sg
one = sp.csr_matrix((np.ones(len(yg)), (np.arange(len(yg)), pg)), shape=(len(yg), N))
zp = sp.hstack([sp.csr_matrix(zg), TAU * one]).tocsr()


def cv(X, y, groups, make):
    o = np.zeros(len(y))
    for g in np.unique(groups):
        te = groups == g; o[te] = make().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return o


def scores(preds, y, ref, winters, mask=None):
    """Brier score, skill against `ref`, AUC, and a 95 % interval from resampling whole winters."""
    m = np.ones(len(y), bool) if mask is None else mask; uw = np.unique(winters[m]); out = {}
    se = {a: np.bincount(winters[m], (p[m] - y[m]) ** 2, minlength=winters.max() + 1)[uw] for a, p in preds.items()}
    draws = rng.integers(0, len(uw), (2000, len(uw)))
    for a, p in preds.items():
        bss = 1 - se[a][draws].sum(1) / se[ref][draws].sum(1)
        out[a] = dict(brier=r3(brier(p[m], y[m])), bss=r3(1 - se[a].sum() / se[ref].sum()),
                      bss_ci=[r3(v) for v in np.percentile(bss, (2.5, 97.5))], auc=r3(roc_auc_score(y[m], p[m])))
    return out


def reliability(p, y):
    b = np.minimum((p * 10).astype(int), 9)
    return [dict(said=r3(p[b == j].mean()), happened=r3(y[b == j].mean()), n=int((b == j).sum())) for j in range(10) if (b == j).any()]


S = Y.sum((0, 1))
clim_g = ((S[None] - Y.sum(1) + .5) / (21 * 7 + 1))[:, None, :].repeat(7, 1).ravel()
perm = rng.permutation(np.arange(1, 82)); fold9 = np.zeros(82, int); fold9[perm] = np.arange(81) % 9
GB = lambda leaf, ms: (lambda: HistGradientBoostingClassifier(random_state=0, max_iter=150, learning_rate=.05, max_leaf_nodes=leaf, min_samples_leaf=ms))
pred_g = {"model": cv(zp, yg, wg, LR), "climatology": clim_g, "era5_raw": (SDp[G0:] >= 3).ravel().astype(float),
          "weather_only": cv(zg, yg, wg, LR), "weather_only_new_provinces": cv(zg, yg, fold9[prov], LR),
          "gradient_boosting": cv(xg, yg, wg, GB(15, 300))}
is_c = P.centre.values[pg]
val = {"ground": {"n": len(yg), "places": N, "winters": 22, "all_places": scores(pred_g, yg, "climatology", wg),
                  "province_centres": scores(pred_g, yg, "climatology", wg, is_c), "reliability": reliability(pred_g["model"], yg)}}

# ---------------------------------------------------------------- station target
G = pd.read_csv(C + "gsod.csv", dtype={"STATION": str, "FRSHTT": str}); G["DATE"] = pd.to_datetime(G.DATE)
f = G.FRSHTT.str.zfill(6); G["snow"] = (f.str[2] == "1").astype(int); G["rain"] = (f.str[1] == "1").astype(int)
G["w"] = G.DATE.dt.year - (G.DATE.dt.month == 1) - W0
G["d"] = (G.DATE - pd.to_datetime((G.w + W0).astype(str) + "-12-29")).dt.days
G = G[(G.w >= 0) & (G.w < 35) & G.d.between(0, 6)]
st = G.groupby("STATION").agg(n=("snow", "size"), r=("rain", "sum"), lat=("LATITUDE", "median"), lon=("LONGITUDE", "median"), el=("ELEVATION", "median"))
st = st[(st.n >= 60) & (st.r > 5) & st.lat.notna() & st.el.notna()]; G = G[G.STATION.isin(st.index)]
xs, _, _, _, sfs = tables(st.lat.values, st.lon.values, st.el.values)
gi = G.STATION.map({s: i for i, s in enumerate(st.index)}).values; ws = G.w.values
xs = xs[ws, G.d.values, gi]; ys = G.snow.values; yr = G.rain.values
mf, sf_ = xs.mean(0), xs.std(0); zs = (xs - mf) / sf_
a = np.zeros((len(st), 35, 2)); np.add.at(a, (gi, ws), np.c_[ys, np.ones(len(ys))]); tot = a.sum(1)
clim_s = (tot[gi, 0] - a[gi, ws, 0] + .5) / (tot[gi, 1] - a[gi, ws, 1] + 1)
pred_s = {"model": cv(zs, ys, ws, LR), "climatology": clim_s, "era5_raw": (sfs[ws, G.d.values, gi] >= .5).astype(float),
          "model_new_stations": cv(zs, ys, rng.permutation(len(st))[gi] % 10, LR), "gradient_boosting": cv(xs, ys, ws, GB(8, 100))}
val["fall"] = {"n": len(ys), "places": len(st), "winters": 35, "all_places": scores(pred_s, ys, "climatology", ws),
               "reliability": reliability(pred_s["model"], ys)}
dry = ys == 0
pr = np.zeros(len(yr))
for g in range(35):
    te = ws == g; pr[te] = LR().fit(zs[~te & dry], yr[~te & dry]).predict_proba(zs[te])[:, 1]
val["rain"] = {"n": int(dry.sum()), "brier": r3(brier(pr[dry], yr[dry])), "auc": r3(roc_auc_score(yr[dry], pr[dry]))}

# ---------------------------------------------------------------- final fits
pack = lambda m, mean, sd, names: dict(names=names, mean=mean.tolist(), sd=sd.tolist(), coef=m.coef_[0][:len(names)].tolist(), b0=float(m.intercept_[0]))
Mg, Mf = LR().fit(zp, yg), LR().fit(zs, ys); Mr = LR().fit(zs[dry], yr[dry])
u = TAU * Mg.coef_[0][len(F.NAMES_GROUND):]
model = {"ground": pack(Mg, mg, sg, F.NAMES_GROUND), "fall": pack(Mf, mf, sf_, F.NAMES_FALL), "rain": pack(Mr, mf, sf_, F.NAMES_FALL),
         "places": [dict(plate=int(P.plate[i]), name=P.name[i], lat=float(P.lat[i]), lon=float(P.lon[i]), elev=float(P.elev[i]), effect=r3(u[i])) for i in cen]}
model["places"].sort(key=lambda z: z["plate"])

z0 = lambda M, X: F.apply(M, X)
lgt = lambda p: np.log(np.clip(p, .001, .999) / (1 - np.clip(p, .001, .999)))


def recalibrate(p, y):
    """(runs x places). Returns leave-one-run-out probabilities and the [a, b] fitted on all runs."""
    fit = lambda a, b: LogisticRegression(C=1e3).fit(lgt(a).reshape(-1, 1), b.ravel()); o = np.zeros_like(p, float)
    for i in range(len(p)):
        k = np.arange(len(p)) != i; o[i] = fit(p[k], y[k]).predict_proba(lgt(p[i]).reshape(-1, 1))[:, 1]
    m = fit(p, y); return o, [float(m.intercept_[0]), float(m.coef_[0][0])]


# ---------------------------------------------------------------- real forecasts, 6 days ahead, winter 2025/26 (model refitted without it)
if os.path.exists(C + "hind.npz"):
    h = np.load(C + "hind.npz"); tr = wg != 21; m2 = LR().fit(zp[tr], yg[tr]); ub = TAU * m2.coef_[0][len(mg):]
    I = lambda a: F.interp(a, P.lat.values, P.lon.values); dz = I(oro) - P.elev.values
    X = F.x_ground(I(h["sd"]), I(h["sf24"]), I(h["sf72"]), I(h["t"]), dz, P.elev.values)
    mem = F.sigmoid((X - mg) / sg @ m2.coef_[0][:len(mg)] + m2.intercept_[0] + ub)
    pf = mem.mean(1); obs = (h["ims"][:, rr, cc] == 4).astype(int); now = (h["ims0"][:, rr, cc] == 4).astype(float)
    raw = (I(h["sd"]) >= 3).mean(1); cl = h["clim"][:, rr, cc] if "clim" in h else None
    # The ECMWF ensemble carries more snow than ERA5, on which the model was trained, so the forecast is recalibrated:
    # logit(p') = a + b logit(p), judged on runs that were left out of the fit.
    pre, (pf, model["ground"]["recal"]) = pf, recalibrate(pf, obs)
    p2 = {"model": pf, "before_recalibration": pre, "ensemble_raw": raw, "same_as_today": now}
    if cl is not None: p2["climatology"] = cl
    ww = np.repeat(np.arange(len(pf)), N); fl = {a: b.ravel() for a, b in p2.items()}
    ref = "climatology" if cl is not None else "same_as_today"
    val["forecast_6_days"] = {"runs": [str(r) for r in h["run"]], "n": int(obs.size), "all_places": scores(fl, obs.ravel(), ref, ww),
        "province_centres": scores(fl, obs.ravel(), ref, ww, np.tile(P.centre.values, len(pf))), "reliability": reliability(pf.ravel(), obs.ravel()),
        "per_run": [dict(run=str(h["run"][i]), said=r3(pf[i, cen].mean()), happened=r3(obs[i, cen].mean()), brier=r3(brier(pf[i, cen], obs[i, cen]))) for i in range(len(pf))]}

    # the same 12 target days, forecast 3 and 9 days ahead; the recalibration of day 6 is carried over unchanged
    for lead in (3, 9):
        f = C + f"hind_lead{lead}.npz"
        if not os.path.exists(f):
            continue
        q3 = np.load(f); X = F.x_ground(I(q3["sd"]), I(q3["sf24"]), I(q3["sf72"]), I(q3["t"]), dz, P.elev.values)
        p3 = F.sigmoid((X - mg) / sg @ m2.coef_[0][:len(mg)] + m2.intercept_[0] + ub).mean(1); r = np.zeros_like(p3)
        for i in range(len(p3)):
            k = np.arange(len(p3)) != i
            r[i] = LogisticRegression(C=1e3).fit(lgt(pre[k]).reshape(-1, 1), obs[k].ravel()).predict_proba(lgt(p3[i]).reshape(-1, 1))[:, 1]
        val[f"forecast_{lead}_days"] = {"province_centres": scores({"model": r.ravel(), "before_recalibration": p3.ravel(), "climatology": fl["climatology"]},
            obs.ravel(), "climatology", ww, np.tile(P.centre.values, len(pf))), "said": r3(r[:, cen].mean()), "happened": r3(obs[:, cen].mean())}

    # falling snow, day 6, against the airports' own weather reports
    mt = pd.read_csv(C + "metar.csv"); days = [str((pd.Timestamp(str(r)) + pd.Timedelta(days=5)).date()) for r in h["run"]]
    ap = mt.groupby("id").agg(lat=("lat", "first"), lon=("lon", "first"), elev=("elev", "first"))
    wide = lambda c: mt[mt.day.isin(days)].pivot(index="day", columns="id", values=c).reindex(index=days, columns=ap.index)
    ok = (wide("n") >= 16).values; ob = np.nan_to_num(wide("snow").astype(float).values)
    I = lambda a: F.interp(a, ap.lat.values, ap.lon.values); dz = I(oro) - ap.elev.values
    pa = z0(model["fall"], F.x_fall(I(h["sf24"]), I(h["tp24"]), I(h["t"]), dz, ap.elev.values)).mean(1)
    pc = z0(model["fall"], tables(ap.lat.values, ap.lon.values, ap.elev.values)[0]).mean((0, 1))[None].repeat(len(days), 0)
    rw = (I(h["sf24"]) >= .5).mean(1); ww = np.repeat(np.arange(len(days)), len(ap)).reshape(ok.shape)
    val["forecast_fall_6_days"] = {"n": int(ok.sum()), "airports": int(ok.any(0).sum()), "snow_reports": int(ob[ok].sum()),
        "all_places": scores({"model": pa[ok], "ensemble_raw": rw[ok], "climatology": pc[ok]}, ob[ok], "climatology", ww[ok]),
        "said": r3(pa[ok].mean()), "happened": r3(ob[ok].mean()), "reliability": reliability(pa[ok], ob[ok])}

# ---------------------------------------------------------------- climatology for the 81 centres
z = lambda M, X, e=0: F.sigmoid((X - np.array(M["mean"])) / np.array(M["sd"]) @ np.array(M["coef"]) + M["b0"] + e)
pG = z(model["ground"], XG[:, :, cen], u[cen]); pF = z(model["fall"], XF[:, :, cen]); pR = (1 - pF) * z(model["rain"], XF[:, :, cen])
dryp = 1 - pF - pR; pS = dryp * (1 - CLOUD[:, :, cen]); pC = dryp - pS
boot = rng.integers(0, NW, (2000, NW))
# regional snow share: satellite cells whose nearest province is this one (1 January)
jan1 = q["t"].astype(str); jan1 = np.array([s[5:] == "01-01" for s in jan1])
clim = []
for j, i in enumerate(cen):
    g, fl = pG[:, :, j].mean(1), pF[:, :, j].mean(1)
    ci = lambda v: [r3(x) for x in np.percentile(v[boot].mean(1), (2.5, 97.5))]
    clim.append(dict(plate=int(P.plate[i]), name=P.name[i], lat=float(P.lat[i]), lon=float(P.lon[i]), elev=int(P.elev[i]), ground=r3(g.mean()), ground_ci=ci(g),
                     fall=r3(fl.mean()), fall_ci=ci(fl), rain=r3(pR[:, :, j].mean()), sun=r3(pS[:, :, j].mean()), cloud=r3(pC[:, :, j].mean()),
                     t=round(float((F.interp(T[:, 3:10], P.lat[i:i+1], P.lon[i:i+1]) + F.LAPSE * (F.interp(oro, P.lat[i:i+1], P.lon[i:i+1]) - P.elev[i])).mean()), 1),
                     sat=[int(v) for v in Y[:, 3, i]]))
clim.sort(key=lambda z: z["plate"])
half = lambda p: (p[:18].mean(), p[18:].mean(), np.percentile(p[18:][rng.integers(0, 18, (4000, 18))].mean((1, 2, 3)) - p[:18][rng.integers(0, 18, (4000, 18))].mean((1, 2, 3)), (2.5, 97.5)))
o, nw, c95 = half(pF)
val["change_in_snowfall"] = dict(first_18_winters=r3(o), last_18_winters=r3(nw), difference_ci=[r3(v) for v in c95])
sat = np.array([c["sat"] for c in clim]).mean(1); md = np.array([c["ground"] for c in clim])
val["model_vs_satellite_count"] = dict(mean_abs_diff=r3(np.abs(sat - md).mean()), corr=r3(np.corrcoef(sat, md)[0, 1]))
json.dump(model, open(HERE + "/model.json", "w"), ensure_ascii=False, indent=1)
json.dump(dict(window="29 Dec-4 Jan", winters="1990/91-2025/26", satellite_years="1 Jan 2005-2026", provinces=clim), open(HERE + "/climatology.json", "w"), ensure_ascii=False, indent=0)
json.dump(val, open(HERE + "/validation.json", "w"), indent=1)
print(json.dumps({k: v for k, v in val.items() if "forecast" in k}))
