"""Turn the newest ECMWF ensemble into live.json for the 81 provinces (run daily by .github/workflows/newyear-live.yml).

  python live.py            -> live.json next to this file
"""
import datetime as dt, json, os
import numpy as np
import ens, features as F

HERE = os.path.dirname(os.path.abspath(__file__))


def season_end(today):
    """5 January of the coming (or current) New Year; between 6 January and 21 December there is nothing to forecast."""
    y = today.year + (today.month > 1 or today.day > 5)
    return dt.date(y, 1, 5)


def main():
    today = dt.datetime.now(dt.timezone.utc).date(); end = season_end(today)
    if (dt.date(end.year, 1, 1) - today).days > 14:
        print("New Year is more than 14 days away: page falls back to the climatology"); return
    M = json.load(open(HERE + "/model.json")); pl = M["places"]
    lat, lon, elev, u = (np.array([p[k] for p in pl]) for k in ("lat", "lon", "elev", "effect"))
    oro = np.array(json.load(open(HERE + "/orography.json")))
    I = lambda a: F.interp(a, lat, lon); dz = I(oro) - elev
    run, days = ens.daily(end); out = []
    for d in days:
        x = F.x_fall(I(d["sf"]), I(d["tp"]), I(d["t"]), dz, elev)
        s = F.apply(M["fall"], x); r = (1 - s) * F.apply(M["rain"], x); rest = 1 - s - r
        cl = np.clip(I(d["tcc"]), 0, 1); sun = rest * (1 - cl)
        g = M["ground"]; xg = F.x_ground(I(d["sd"]), I(d["sf24"]), I(d["sf72"]), I(d["t24"]), dz, elev)
        gr = F.sigmoid((xg - np.array(g["mean"])) / np.array(g["sd"]) @ np.array(g["coef"]) + g["b0"] + u)
        a, b = g["recal"]; q = np.clip(gr.mean(0), .001, .999); gr = F.sigmoid(a + b * np.log(q / (1 - q)))[None]
        t = I(d["t"]) + F.LAPSE * dz
        m = lambda a: [round(float(v), 3) for v in a.mean(0)]
        out.append(dict(date=str(d["date"]), fall=m(s), rain=m(r), sun=m(sun), cloud=m(rest - sun), ground=m(gr),
                        t=[round(float(v), 1) for v in t.mean(0)], t_lo=[round(float(v), 1) for v in np.percentile(t, 10, axis=0)],
                        t_hi=[round(float(v), 1) for v in np.percentile(t, 90, axis=0)]))
    json.dump(dict(run=run.strftime("%Y-%m-%dT00:00Z"), members=50, plates=[p["plate"] for p in pl], days=out),
              open(HERE + "/live.json", "w"), separators=(",", ":"))
    print("live.json", run, len(out), "days")


if __name__ == "__main__":
    main()
