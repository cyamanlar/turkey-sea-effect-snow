"""Does humidity improve the model for falling snow? (Jennings et al. 2018 say the rain-snow temperature depends on it.)

  python test_humidity.py CACHE_DIR      winters are left out one by one; the interval resamples whole winters
"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import features as F

C = sys.argv[1] + "/"; NW = 36
L = lambda v: np.load(C + f"era_{v}.npz")["x"]
oro = np.load(C + "era_orog.npy"); g = oro.shape
total = lambda a: a.reshape(NW, 10, 24, *g).sum(2) * 1000
mean = lambda a: np.stack([a[:, 4 * d + 1:4 * d + 5].mean(1) for d in range(10)], 1)
t2, td = (L(v).reshape(NW, 41, *g) - 273.15 for v in ("2m_temperature", "2m_dewpoint_temperature"))
es = lambda t: 6.112 * np.exp(17.62 * t / (243.12 + t))
SF, TP, T, RH = total(L("snowfall")), total(L("total_precipitation")), mean(t2), mean(np.clip(es(td) / es(t2) * 100, 5, 100))
G = pd.read_csv(C + "gsod.csv", dtype={"STATION": str, "FRSHTT": str}); G["DATE"] = pd.to_datetime(G.DATE)
f = G.FRSHTT.str.zfill(6); G["snow"] = (f.str[2] == "1").astype(int); G["rain"] = (f.str[1] == "1").astype(int)
G["w"] = G.DATE.dt.year - (G.DATE.dt.month == 1) - 1990
G["d"] = (G.DATE - pd.to_datetime((G.w + 1990).astype(str) + "-12-29")).dt.days
G = G[(G.w >= 0) & (G.w < 35) & G.d.between(0, 6)]
st = G.groupby("STATION").agg(n=("snow", "size"), r=("rain", "sum"), lat=("LATITUDE", "median"), lon=("LONGITUDE", "median"), el=("ELEVATION", "median"))
st = st[(st.n >= 60) & (st.r > 5) & st.lat.notna() & st.el.notna()]; G = G[G.STATION.isin(st.index)]
I = lambda a: F.interp(a, st.lat.values, st.lon.values)[:, 3:10]
dz = F.interp(oro, st.lat.values, st.lon.values) - st.el.values
k = (G.w.values, G.d.values, G.STATION.map({s: i for i, s in enumerate(st.index)}).values)
X = F.x_fall(I(SF), I(TP), I(T), dz, st.el.values)[k]; rh = I(RH)[k]; y, w = G.snow.values, G.w.values


def error(X):
    Z = (X - X.mean(0)) / X.std(0); p = np.zeros(len(y))
    for q in range(35):
        te = w == q; p[te] = LogisticRegression(max_iter=500).fit(Z[~te], y[~te]).predict_proba(Z[te])[:, 1]
    return (p - y) ** 2


a, b = error(X), error(np.c_[X, rh, rh * np.clip(X[:, 2], -6, 8)])
n = np.bincount(w, minlength=35); d = np.bincount(w, b - a, minlength=35); r = np.random.default_rng(1).integers(0, 35, (4000, 35))
print("Brier without humidity %.4f, with humidity %.4f, difference %s" % (a.mean(), b.mean(), np.percentile(d[r].sum(1) / n[r].sum(1), (2.5, 97.5)).round(5)))
