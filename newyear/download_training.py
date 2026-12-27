"""Download everything the New Year snow model is trained on (public, no account needed).

  python download_training.py CACHE_DIR [ims] [era5] [gsod] [places]

ERA5   ARCO-ERA5 on Google Cloud, 0.25 deg hourly, winters 1990/91-2025/26, 26 Dec-5 Jan (about 28 GB read, 60 MB kept)
IMS    NOAA/NSIDC G02156 daily snow cover, 4 km, 29 Dec-4 Jan, winters 2004/05-2025/26
GSOD   NOAA Global Summary of the Day, Turkish stations, 26 Dec-7 Jan
places GeoNames (CC-BY 4.0): province and district centres with elevation
"""
import datetime as dt, gzip, io, os, re, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests

S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=40, max_retries=4))
IMS = "https://noaadata.apps.nsidc.org/NOAA/G02156/"
ERA = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/"


def ims(out):
    grid = lambda n: np.frombuffer(gzip.decompress(S.get(IMS + "metadata/" + n).content), "<f4").reshape(6144, 6144)
    la, lo = grid("imslat_4km.bin.gz"), grid("imslon_4km.bin.gz")
    r, c = np.where((la > 35.3) & (la < 42.7) & (lo > 25) & (lo < 45.5))
    box = np.s_[r.min():r.max() + 1, c.min():c.max() + 1]
    names = {}
    for y in range(2004, 2027):
        for n in re.findall('href="(ims[^"]*gz)"', S.get(IMS + f"4km/{y}/").text):
            names[n[3:10]] = f"4km/{y}/{n}"

    def one(d):
        k = f"{d.year}{d.timetuple().tm_yday:03d}"
        if k not in names:
            return None
        rows = [l.rstrip() for l in gzip.decompress(S.get(IMS + names[k], timeout=120).content).split(b"\n")]
        rows = [l for l in rows if len(l) == 6144 and l[:50].isdigit()]
        assert len(rows) == 6144, names[k]
        a = np.frombuffer(b"".join(rows), "u1").reshape(6144, 6144) - 48
        return a[::-1][box].copy()           # the ASCII rows run south to north, the lat/lon files north to south

    # The file named day D (00 UTC) is the analysis made at the end of day D-1: "New Year's midnight" for 1 January.
    days = [dt.date(y, 12, 29) + dt.timedelta(i) for y in range(2004, 2026) for i in range(7)]
    with ThreadPoolExecutor(6) as ex:
        res = [(d, x) for d, x in zip(days, ex.map(one, days)) if x is not None]
    np.savez_compressed(out + "/ims.npz", t=np.array([str(d) for d, _ in res], "datetime64[D]"),
                        x=np.stack([x for _, x in res]), lat=la[box], lon=lo[box])


def era5(out):
    import numcodecs
    dec = numcodecs.Blosc()
    box = np.s_[int((90 - 43) / .25):int((90 - 35) / .25) + 1, int(25 / .25):int(46 / .25) + 1]

    def one(job):
        v, t = job
        i = int((t - dt.datetime(1900, 1, 1)).total_seconds() // 3600)
        for k in range(5):
            r = S.get(f"{ERA}{v}/{i}.0.0", timeout=60)
            if r.status_code == 200:
                return np.frombuffer(dec.decode(r.content), "<f4").reshape(721, 1440)[box].copy()
            time.sleep(1 + k)
        raise RuntimeError(job)

    starts = [dt.datetime(y, 12, 26) for y in range(1990, 2026)]
    H = lambda h: dt.timedelta(hours=h)
    plan = {"snowfall": range(1, 241), "total_precipitation": range(1, 241), "2m_temperature": range(0, 241, 6), "2m_dewpoint_temperature": range(0, 241, 6),
            "snow_depth": range(0, 241, 24), "total_cloud_cover": [24 * d + h for d in range(3, 10) for h in (6, 9, 12)]}
    for v, hours in plan.items():
        jobs = [(v, s + H(h)) for s in starts for h in hours]
        with ThreadPoolExecutor(32) as ex:
            x = np.stack(list(ex.map(one, jobs)))
        np.savez_compressed(f"{out}/era_{v}.npz", t=np.array([t for _, t in jobs], "datetime64[h]"), x=x)
    x = one_static(dec, box); np.save(out + "/era_orog.npy", x)


def one_static(dec, box):
    """ERA5 orography (m); it does not change with time, so any hour will do (here 1 Jan 2020)."""
    i = int((dt.datetime(2020, 1, 1) - dt.datetime(1900, 1, 1)).total_seconds() // 3600)
    b = S.get(f"{ERA}geopotential_at_surface/{i}.0.0").content
    return np.frombuffer(dec.decode(b), "<f4").reshape(721, 1440)[box] / 9.80665


def gsod(out):
    h = pd.read_csv(io.BytesIO(S.get("https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv").content), dtype=str)
    h = h[h.CTRY == "TU"]; h.to_csv(out + "/isd.csv", index=False)

    def one(a):
        r = S.get("https://noaa-gsod-pds.s3.amazonaws.com/%d/%s.csv" % a, timeout=60)
        if r.status_code != 200:
            return None
        d = pd.read_csv(io.StringIO(r.text), dtype={"STATION": str, "FRSHTT": str}); d["DATE"] = pd.to_datetime(d.DATE)
        m, n = d.DATE.dt.month, d.DATE.dt.day
        return d[((m == 12) & (n >= 26)) | ((m == 1) & (n <= 7))]

    with ThreadPoolExecutor(20) as ex:
        g = [x for x in ex.map(one, [(y, u + w) for u, w in zip(h.USAF, h.WBAN) for y in range(1990, 2027)])
             if x is not None and len(x)]
    pd.concat(g).to_csv(out + "/gsod.csv", index=False)


def places(out):
    z = zipfile.ZipFile(io.BytesIO(S.get("https://download.geonames.org/export/dump/TR.zip").content))
    z.extract("TR.txt", out)


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for f in sys.argv[2:] or ["ims", "era5", "gsod", "places"]:
        globals()[f](out); print("done:", f, flush=True)
