"""Download the newest ECMWF open-data ensemble (50 perturbed members, 0.25 deg) and cut out Tuerkiye.

Source: ECMWF open data (CC-BY-4.0), AWS mirror. Only the byte ranges that are needed are read.
Returns daily fields per member for every UTC day that the run covers completely.
"""
import json, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, eccodes

MIRRORS = ["https://storage.googleapis.com/ecmwf-open-data",      # tried in turn: mirrors throttle now and then
           "https://ecmwf-forecasts.s3.amazonaws.com",
           "https://data.ecmwf.int/forecasts"]
LAT0, LAT1, LON0, LON1 = 43.0, 35.0, 25.0, 46.0          # same box as the ERA5 training data
J0, J1 = int((90 - LAT0) / .25), int((90 - LAT1) / .25) + 1
S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16, max_retries=4))


def newest_run(last_step, now=None):
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    for back in range(0, 4):
        run = (now - dt.timedelta(days=back)).replace(hour=0, minute=0, second=0, microsecond=0)
        if any(S.head(url(run, last_step, m) + ".index", timeout=30).status_code == 200 for m in range(3)):
            return run
    raise RuntimeError("no complete 00 UTC ensemble run in the last 4 days")


def url(run, step, m=0):
    return f"{MIRRORS[m % len(MIRRORS)]}/{run:%Y%m%d}/00z/ifs/0p25/enfo/{run:%Y%m%d}000000-{step}h-enfo-ef"


def _decode(buf):
    h = eccodes.codes_new_from_message(buf)
    try:
        ni = eccodes.codes_get(h, "Ni"); nj = eccodes.codes_get(h, "Nj")
        lon0 = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
        v = eccodes.codes_get_values(h).reshape(nj, ni)
    finally:
        eccodes.codes_release(h)
    i0 = int(round(((LON0 - lon0) % 360) / .25)); n = int((LON1 - LON0) / .25) + 1
    return v[J0:J1, i0:i0 + n].astype("f4")


def field(run, step, param):
    """(50, lat, lon) array for one surface parameter and step."""
    for k in range(5):
        try:
            idx = [json.loads(l) for l in S.get(url(run, step, k) + ".index", timeout=60).content.decode().splitlines()]
            idx = sorted((r for r in idx if r["param"] == param and r["levtype"] == "sfc" and r["type"] == "pf"),
                         key=lambda r: int(r["number"]))
            out = []
            def one(r):
                a, n = r["_offset"], r["_length"]
                for m in range(9):
                    q = S.get(url(run, step, m) + ".grib2", headers={"Range": f"bytes={a}-{a+n-1}"}, timeout=120)
                    if q.status_code == 206 and len(q.content) == n:
                        return q.content
                    time.sleep(1 + m)
                raise IOError(f"bad range answer {q.status_code}")
            with ThreadPoolExecutor(8) as ex:
                out = [_decode(b) for b in ex.map(one, idx)]
            if len(out) != 50:
                raise IOError(f"{param} {step} h: {len(out)} members")
            return np.stack(out)
        except Exception as e:
            err = e; time.sleep(3 * (k + 1))
    raise RuntimeError(f"{param} step {step}: {err}")


def daily(last_day, run=None):
    """Daily member fields up to and including `last_day` (UTC days), plus the snowfall of the three days before the run.

    Snow depth is taken at 00 UTC, the start of the day (03:00 in Tuerkiye); for 1 January that is New Year's night.
    """
    if run is None:
        guess = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
        need = (dt.datetime.combine(last_day, dt.time()) - guess).days + 1
        run = newest_run(max(24, min(360, need * 24)))
    ndays = max(1, min(15, (last_day - run.date()).days + 1))
    acc = {p: [field(run, d * 24, p) if d else 0 for d in range(ndays + 1)] for p in ("sf", "tp")}
    t2 = {h: field(run, h, "2t") - 273.15 for h in range(6, ndays * 24 + 1, 6)}
    # what fell just before the run started: first 24 h of the three earlier runs
    sf = [field(run - dt.timedelta(days=k), 24, "sf") * 1000 for k in (3, 2, 1)]
    t = [np.mean([field(run - dt.timedelta(days=1), h, "2t") - 273.15 for h in (6, 12, 18, 24)], axis=0)]
    sf += [np.maximum(acc["sf"][d + 1] - acc["sf"][d], 0) * 1000 for d in range(ndays)]
    t += [np.mean([t2[d * 24 + h] for h in (6, 12, 18, 24)], axis=0) for d in range(ndays)]
    days = [dict(date=(run + dt.timedelta(days=d)).date(), sf=sf[d + 3], tp=np.maximum(acc["tp"][d + 1] - acc["tp"][d], 0) * 1000,
                 t=t[d + 1], sd=field(run, d * 24, "sd") * 1000, sf24=sf[d + 2], sf72=sf[d] + sf[d + 1] + sf[d + 2], t24=t[d],
                 tcc=np.mean([field(run, d * 24 + h, "tcc") for h in (6, 12)], axis=0)) for d in range(ndays)]
    return run, days
