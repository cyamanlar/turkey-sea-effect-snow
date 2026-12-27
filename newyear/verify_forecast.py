"""Real forecast test: ECMWF ensemble runs of winter 2025/26, 6 days ahead, against the IMS satellite snow map.

  python verify_forecast.py CACHE_DIR      -> CACHE_DIR/hind.npz (member fields), scored in train.py
"""
import datetime as dt, sys, time
import numpy as np, ens
from download_training import S, IMS
import gzip, re

LEAD = 6
RUNS = [dt.datetime(2025, 12, 5) + dt.timedelta(days=7 * k) for k in range(12)]   # 26 Dec 2025 -> New Year 2026 is one of them


def main(out):
    z = np.load(out + "/ims.npz"); names = {}
    for y in range(2004, 2027):
        for n in re.findall('href="(ims[^"]*gz)"', S.get(IMS + f"4km/{y}/").text):
            names[n[3:10]] = f"4km/{y}/{n}"
    grid = np.frombuffer(gzip.decompress(S.get(IMS + "metadata/imslat_4km.bin.gz").content), "<f4").reshape(6144, 6144)
    lo = np.frombuffer(gzip.decompress(S.get(IMS + "metadata/imslon_4km.bin.gz").content), "<f4").reshape(6144, 6144)
    r, c = np.where((grid > 35.3) & (grid < 42.7) & (lo > 25) & (lo < 45.5))
    box = np.s_[r.min():r.max() + 1, c.min():c.max() + 1]
    keep = {k: [] for k in ("run", "sf24", "sf72", "sd", "t", "ims", "ims0", "clim", "tp24")}

    def sat(d):
        b = gzip.decompress(S.get(IMS + names[f"{d.year}{d.timetuple().tm_yday:03d}"]).content).split(b"\n")
        rows = [l.rstrip() for l in b]; rows = [l for l in rows if len(l) == 6144 and l[:50].isdigit()]
        return (np.frombuffer(b"".join(rows), "u1").reshape(6144, 6144) - 48)[::-1][box].copy()

    def usual(d):
        """Share of the other winters with snow on the same calendar date (20-21 winters)."""
        days = [dt.date(d.year - k, d.month, min(d.day, 28) if d.month == 2 else d.day) for k in range(1, 22)]
        days = [x for x in days if f"{x.year}{x.timetuple().tm_yday:03d}" in names]
        return np.mean([sat(x) == 4 for x in days], axis=0).astype("f4")

    for run in RUNS:
        h = LEAD * 24
        try:
            a72, a24, a0 = (ens.field(run, s, "sf") * 1000 for s in (h - 72, h - 24, h))
            sd = ens.field(run, h, "sd") * 1000
            t = np.mean([ens.field(run, s, "2t") - 273.15 for s in (h - 18, h - 12, h - 6, h)], axis=0)
        except RuntimeError as e:
            print("skip", run, e, flush=True); continue
        tp = np.maximum(ens.field(run, h, "tp") - ens.field(run, h - 24, "tp"), 0) * 1000
        day = (run + dt.timedelta(days=LEAD)).date()
        for k, v in dict(run=str(run.date()), sf24=np.maximum(a0 - a24, 0), sf72=np.maximum(a0 - a72, 0), sd=sd, t=t,
                         ims=sat(day), ims0=sat(run.date()), clim=usual(day), tp24=tp).items():
            keep[k].append(v)
        print("ok", run.date(), "->", day, flush=True)
    np.savez_compressed(out + "/hind.npz", **{k: np.array(v) for k, v in keep.items()})


def other_leads(out):
    """The same target days forecast 3 and 9 days ahead -> CACHE_DIR/hind_lead3.npz, hind_lead9.npz"""
    for lead in (3, 9):
        keep = {k: [] for k in ("sf24", "sf72", "sd", "t")}; h = lead * 24
        for r in RUNS:
            run = r + dt.timedelta(days=LEAD - lead)
            a72 = ens.field(run, h - 72, "sf") * 1000 if h > 72 else 0
            a24, a0 = (ens.field(run, s, "sf") * 1000 for s in (h - 24, h))
            keep["sf24"].append(np.maximum(a0 - a24, 0)); keep["sf72"].append(np.maximum(a0 - a72, 0))
            keep["sd"].append(ens.field(run, h, "sd") * 1000)
            keep["t"].append(np.mean([ens.field(run, s, "2t") - 273.15 for s in (h - 18, h - 12, h - 6, h)], axis=0))
        np.savez_compressed(out + f"/hind_lead{lead}.npz", **{k: np.array(v) for k, v in keep.items()})


def metar(out):
    """Snow in the hourly weather reports of Turkish airports (Iowa Environmental Mesonet) on every winter 2025/26 target day."""
    import io, json, pandas as pd
    st = json.loads(S.get("https://mesonet.agron.iastate.edu/geojson/network/TR__ASOS.geojson", timeout=60).content)["features"]
    rows = []
    for f in st:
        i = f["id"]; lon, lat = f["geometry"]["coordinates"][:2]
        for k in range(4):
            r = S.get("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?data=wxcodes&year1=2025&month1=12&day1=10&year2=2026&month2=2&day2=26"
                      f"&station={i}&tz=Etc/UTC&format=onlycomma&latlon=no&missing=empty&report_type=3&report_type=4", timeout=120)
            if r.status_code == 200:
                break
            time.sleep(5 * (k + 1))
        d = pd.read_csv(io.StringIO(r.text))
        if len(d) < 100:
            continue
        d["day"] = d.valid.str[:10]; d["snow"] = d.wxcodes.fillna("").str.contains("SN|SG|PL|GS")
        g = d.groupby("day").agg(n=("snow", "size"), snow=("snow", "any")).reset_index()
        rows.append(g.assign(id=i, lat=lat, lon=lon, elev=f["properties"]["elevation"]))
    pd.concat(rows).to_csv(out + "/metar.csv", index=False)


if __name__ == "__main__":
    metar(sys.argv[1])
    main(sys.argv[1])
    other_leads(sys.argv[1])
