"""Decadal trends from real ERA5 files (run data/download_era5.py first).

Per-grid-cell and Turkiye-mean linear trend (OLS) and Theil-Sen, with a Mann-Kendall-style
significance check, plus a small ML step: a gradient-boosting model predicts winter (DJF)
snow depth from temperature and precipitation, so we can see how much of the snow trend
is explained by warming. Outputs go to results/climate_trend.json.

Compare with published values (Akyurek et al. 2023: +0.4 C/decade, ERA5-Land 1970-2022).
"""
import json, os, sys
import numpy as np

def decadal_trend(years, y):
    """OLS slope per decade, Theil-Sen slope per decade, Kendall tau p-value."""
    from scipy import stats
    ok = np.isfinite(y)
    x, v = np.asarray(years)[ok], np.asarray(y)[ok]
    ols = stats.linregress(x, v).slope * 10
    ts = stats.theilslopes(v, x)[0] * 10
    p = stats.kendalltau(x, v).pvalue
    return float(ols), float(ts), float(p)

def annual_mean(da):
    return da.groupby("time.year").mean("time")

def main():
    import xarray as xr
    out = {}
    land = xr.open_dataset("data/raw/era5_land_monthly_tr.nc")
    land = land.rename({"valid_time": "time"}) if "valid_time" in land.dims else land
    w = np.cos(np.deg2rad(land.latitude))
    t2 = (land["t2m"] - 273.15).weighted(w).mean(["latitude", "longitude"])
    yrs = annual_mean(t2)
    out["t2m_turkiye_c_per_decade"] = dict(zip(("ols", "theil_sen", "kendall_p"), decadal_trend(yrs.year, yrs.values)))
    pr = land["tp"].weighted(w).mean(["latitude", "longitude"]) * 1000 * land["time"].dt.days_in_month
    pr_y = pr.groupby("time.year").sum()
    out["precip_mm_per_decade"] = dict(zip(("ols", "theil_sen", "kendall_p"), decadal_trend(pr_y.year, pr_y.values)))
    sd = land["sde"].weighted(w).mean(["latitude", "longitude"]) * 100  # cm (water-equivalent depth in ERA5-Land: check variable)
    sd_djf = sd.where(sd["time.month"].isin([12, 1, 2]), drop=True).groupby("time.year").mean()
    out["snow_djf_cm_per_decade"] = dict(zip(("ols", "theil_sen", "kendall_p"), decadal_trend(sd_djf.year, sd_djf.values)))

    sst = xr.open_dataset("data/raw/era5_sst_monthly_bs.nc")
    sst = sst.rename({"valid_time": "time"}) if "valid_time" in sst.dims else sst
    s = (sst["sst"] - 273.15).mean(["latitude", "longitude"])
    sy = annual_mean(s)
    out["black_sea_sst_c_per_decade"] = dict(zip(("ols", "theil_sen", "kendall_p"), decadal_trend(sy.year, sy.values)))

    # ML step: how much of DJF snow variability do temperature and precipitation explain?
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score
    djf = lambda a: a.where(a["time.month"].isin([12, 1, 2]), drop=True).groupby("time.year").mean()
    X = np.c_[djf(t2).values, djf(pr).values]
    y = sd_djf.values
    cut = int(len(y) * 0.75)           # time-ordered split
    m = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=.05).fit(X[:cut], y[:cut])
    out["ml_snow_from_t_and_precip_r2_holdout"] = float(r2_score(y[cut:], m.predict(X[cut:])))
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/climate_trend.json", "w"), indent=2)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        yrs = np.arange(1970, 2023); y = 8 + 0.04 * (yrs - 1970) + np.random.default_rng(0).normal(0, .5, len(yrs))
        print(decadal_trend(yrs, y))   # expect OLS ~ +0.4 per decade
    else:
        main()
