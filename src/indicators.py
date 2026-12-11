"""Physical ingredients of sea-effect snow (SES) and a rule-based baseline.

Thresholds follow the UCAR MetEd ocean-effect guidance (Great Lakes derived):
  * SST - T850 >= ~13 C
  * mixed layer >= ~1 km
  * fetch >= ~160 km for significant snow (~80 km flurries)
  * low-level wind ~10-25 kt (15-20 kt optimal)
  * direction change in the mixed layer < ~30 deg (> ~60 deg suppresses bands)

These are PRIORS from another region, not Turkish calibrations.
"""
from __future__ import annotations

import numpy as np

DT_MIN = 13.0
FETCH_MIN_KM = 160.0
WIND_MIN_KT, WIND_MAX_KT = 10.0, 25.0
SHEAR_MAX_DEG = 30.0
MIXED_LAYER_MIN_KM = 1.0


def delta_t(sst_c, t850_c):
    """Thermal contrast between sea surface and 850 hPa (deg C)."""
    return np.asarray(sst_c, float) - np.asarray(t850_c, float)


def direction_change(dir_sfc_deg, dir_850_deg):
    """Smallest absolute angle between two wind directions (deg, 0-180)."""
    d = np.abs(np.asarray(dir_sfc_deg, float) - np.asarray(dir_850_deg, float)) % 360.0
    return np.where(d > 180.0, 360.0 - d, d)


def rule_baseline(dt, wind_kt, shear_deg, fetch_km, ml_km):
    """Boolean SES-favourable flag from the threshold rules."""
    return (
        (dt >= DT_MIN)
        & (fetch_km >= FETCH_MIN_KM)
        & (wind_kt >= WIND_MIN_KT)
        & (wind_kt <= WIND_MAX_KT)
        & (shear_deg <= SHEAR_MAX_DEG)
        & (ml_km >= MIXED_LAYER_MIN_KM)
    )


SHEAR_MAX_DEG_TR = 60.0  # Istanbul airports 2009-2018: <=60 deg in 71% of SES vs 52% of other snow (Yavuz et al. 2022)


def rule_baseline_tr(dt, wind_kt, shear_deg, fetch_km, ml_km):
    """Same rule with the direction-change limit relaxed to the Istanbul-informed 60 deg."""
    return (
        (dt >= DT_MIN)
        & (fetch_km >= FETCH_MIN_KM)
        & (wind_kt >= WIND_MIN_KT)
        & (wind_kt <= WIND_MAX_KT)
        & (shear_deg <= SHEAR_MAX_DEG_TR)
        & (ml_km >= MIXED_LAYER_MIN_KM)
    )
