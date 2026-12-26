"""Shared pieces: places, grid interpolation, and the 'weather -> what people see' feature tables."""
import numpy as np, pandas as pd

LAT0, LON0, STEP = 43.0, 25.0, 0.25
LAPSE = 0.0065                      # K per m, standard atmosphere
PLATE = {"Adana":1,"Adıyaman":2,"Afyonkarahisar":3,"Ağrı":4,"Amasya":5,"Ankara":6,"Antalya":7,"Artvin":8,"Aydın":9,
 "Balıkesir":10,"Bilecik":11,"Bingöl":12,"Bitlis":13,"Bolu":14,"Burdur":15,"Bursa":16,"Çanakkale":17,"Çankırı":18,"Çorum":19,
 "Denizli":20,"Diyarbakır":21,"Edirne":22,"Elazığ":23,"Erzincan":24,"Erzurum":25,"Eskişehir":26,"Gaziantep":27,"Giresun":28,
 "Gümüşhane":29,"Hakkâri":30,"Hatay":31,"Isparta":32,"Mersin":33,"İstanbul":34,"İzmir":35,"Kars":36,"Kastamonu":37,"Kayseri":38,
 "Kırklareli":39,"Kırşehir":40,"Kocaeli":41,"Konya":42,"Kütahya":43,"Malatya":44,"Manisa":45,"Kahramanmaraş":46,"Mardin":47,
 "Muğla":48,"Muş":49,"Nevşehir":50,"Niğde":51,"Ordu":52,"Rize":53,"Sakarya":54,"Samsun":55,"Siirt":56,"Sinop":57,"Sivas":58,
 "Tekirdağ":59,"Tokat":60,"Trabzon":61,"Tunceli":62,"Şanlıurfa":63,"Uşak":64,"Van":65,"Yozgat":66,"Zonguldak":67,"Aksaray":68,
 "Bayburt":69,"Karaman":70,"Kırıkkale":71,"Batman":72,"Şırnak":73,"Bartın":74,"Ardahan":75,"Iğdır":76,"Yalova":77,"Karabük":78,
 "Kilis":79,"Osmaniye":80,"Düzce":81}
ALIAS = {"Antakya": "Hatay", "İzmit": "Kocaeli", "Adapazarı": "Sakarya", "Istanbul": "İstanbul"}


def places(txt):
    t = pd.read_csv(txt, sep="\t", header=None, dtype=str, quoting=3)
    p = t[t[7].isin(["PPLA", "PPLC", "PPLA2"])][[1, 4, 5, 7, 10, 16]]
    p.columns = ["name", "lat", "lon", "kind", "adm", "elev"]
    p = p.astype({"lat": float, "lon": float, "elev": float}).reset_index(drop=True)
    p["centre"] = p.kind != "PPLA2"
    p.loc[p.centre, "name"] = p.name[p.centre].replace(ALIAS)
    prov = p[p.centre].set_index("adm")["name"]
    p["prov"] = p.adm.map(prov)
    p["plate"] = p.prov.map(PLATE)
    assert p.centre.sum() == 81 and p.plate[p.centre].nunique() == 81
    return p.drop(columns=["kind", "adm"])


def interp(field, lat, lon):
    """Bilinear interpolation of (..., lat, lon) to points -> (..., n)."""
    y = (LAT0 - np.asarray(lat)) / STEP; x = (np.asarray(lon) - LON0) / STEP
    j = np.clip(np.floor(y).astype(int), 0, field.shape[-2] - 2); i = np.clip(np.floor(x).astype(int), 0, field.shape[-1] - 2)
    b, a = y - j, x - i
    return (field[..., j, i] * (1 - b) * (1 - a) + field[..., j, i + 1] * (1 - b) * a
            + field[..., j + 1, i] * b * (1 - a) + field[..., j + 1, i + 1] * b * a)


def lg(x, eps):
    return np.log(np.maximum(x, 0) + eps) - np.log(eps)


def x_fall(sf, tp, t, dz, elev):
    """Snow (or rain) seen falling on a UTC day. sf, tp mm; t day-mean deg C on the model grid; dz = model height - place height."""
    tt = t + LAPSE * dz
    return np.stack([lg(sf, .05), lg(tp, .05), tt, np.maximum(tt, 0), np.maximum(tt - 3, 0), np.maximum(-tt - 5, 0),
                     lg(tp, .05) * np.clip(tt, -6, 8), np.broadcast_to(elev / 1000, tt.shape)], -1)


def x_ground(sd, sf24, sf72, t24, dz, elev):
    """Snow lying at 00 UTC. sd mm water; sf24/sf72 snow of the last 24/72 h; t24 mean of the last 24 h."""
    tt = t24 + LAPSE * dz
    s = lg(sd, .3)
    return np.stack([s, np.maximum(s - 2.5, 0), lg(sf24, .1), lg(sf72, .1), tt, np.maximum(tt, 0), np.maximum(tt - 4, 0),
                     s * np.clip(tt, -8, 6), np.broadcast_to(np.clip(dz, -800, 800) / 1000, tt.shape), np.broadcast_to(elev / 1000, tt.shape)], -1)


NAMES_FALL = ["log snowfall", "log precip", "T", "T>0", "T>3", "T<-5", "precip x T", "elevation"]
NAMES_GROUND = ["log snow water", "deep snow", "log snow 24h", "log snow 72h", "T", "T>0", "T>4", "snow x T", "model-place height", "elevation"]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def apply(model, X):
    return sigmoid((X - np.array(model["mean"])) / np.array(model["sd"]) @ np.array(model["coef"]) + model["b0"])
