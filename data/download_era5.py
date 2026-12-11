"""Download real ERA5 / ERA5-Land monthly data for Turkiye (needs a free CDS account).

Setup:  pip install cdsapi ; put your key in ~/.cdsapirc (https://cds.climate.copernicus.eu)
Run:    python data/download_era5.py
Output: data/raw/era5_land_monthly_tr.nc   (2m temperature, snow depth, precipitation)
        data/raw/era5_sst_monthly_bs.nc    (sea surface temperature, Black Sea box)
"""
import os
import cdsapi

os.makedirs("data/raw", exist_ok=True)
c = cdsapi.Client()
YEARS = [str(y) for y in range(1970, 2023)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]
TURKIYE = [42.5, 25.5, 35.5, 45.0]   # N, W, S, E
BLACK_SEA = [46.0, 27.5, 41.0, 41.8]

c.retrieve("reanalysis-era5-land-monthly-means", {
    "product_type": "monthly_averaged_reanalysis",
    "variable": ["2m_temperature", "snow_depth", "total_precipitation"],
    "year": YEARS, "month": MONTHS, "time": "00:00", "area": TURKIYE,
    "data_format": "netcdf"}, "data/raw/era5_land_monthly_tr.nc")

c.retrieve("reanalysis-era5-single-levels-monthly-means", {
    "product_type": "monthly_averaged_reanalysis",
    "variable": ["sea_surface_temperature"],
    "year": [str(y) for y in range(1982, 2023)], "month": MONTHS, "time": "00:00",
    "area": BLACK_SEA, "data_format": "netcdf"}, "data/raw/era5_sst_monthly_bs.nc")
print("done")
