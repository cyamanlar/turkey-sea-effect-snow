"""Download real ERA5 / ERA5-Land monthly data for Turkiye (needs a free CDS account).

Setup:  pip install cdsapi xarray netcdf4 ; put your key in ~/.cdsapirc (https://cds.climate.copernicus.eu)
        Accept the licences of "ERA5-Land monthly averaged data" and "ERA5 monthly averaged data on
        single levels" once on the CDS website (Download tab, bottom), or the request is refused.
Run:    python data/download_era5.py          (from any folder; paths are relative to the project)
Output: data/raw/era5_land_monthly_tr.nc   (2m temperature, snow depth, precipitation)
        data/raw/era5_sst_monthly_bs.nc    (sea surface temperature, Black Sea box)
        data/raw/era5_t850_monthly_bs.nc   (850 hPa temperature, Black Sea box: for SST - T850)
Files that already exist are skipped. If the CDS returns a zip (several NetCDF files), it is
unpacked and merged into the single file name above.
"""
import os, sys, zipfile, glob, shutil
import cdsapi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
os.makedirs(RAW, exist_ok=True)
YEARS = [str(y) for y in range(1970, 2023)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]
TURKIYE = [42.5, 25.5, 35.5, 45.0]   # N, W, S, E
BLACK_SEA = [46.0, 27.5, 41.0, 41.8]


def fetch(c, dataset, req, target):
    if os.path.exists(target):
        print("skip (exists):", target); return
    tmp = target + ".download"
    print("requesting", dataset, "->", os.path.basename(target))
    c.retrieve(dataset, req, tmp)
    if zipfile.is_zipfile(tmp):                       # several NetCDF files in one zip
        import xarray as xr
        d = tmp + "_unzipped"; shutil.rmtree(d, ignore_errors=True)
        zipfile.ZipFile(tmp).extractall(d)
        parts = sorted(glob.glob(os.path.join(d, "**", "*.nc"), recursive=True))
        print("  zip with", len(parts), "files -> merging")
        xr.merge([xr.open_dataset(p) for p in parts], compat="override").to_netcdf(target)
        shutil.rmtree(d, ignore_errors=True); os.remove(tmp)
    else:
        os.replace(tmp, target)
    print("  wrote", target, round(os.path.getsize(target) / 1e6, 1), "MB")


def main():
    c = cdsapi.Client()
    fetch(c, "reanalysis-era5-land-monthly-means", {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ["2m_temperature", "snow_depth", "total_precipitation"],
        "year": YEARS, "month": MONTHS, "time": ["00:00"], "area": TURKIYE,
        "data_format": "netcdf", "download_format": "unarchived"},
        os.path.join(RAW, "era5_land_monthly_tr.nc"))
    fetch(c, "reanalysis-era5-single-levels-monthly-means", {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ["sea_surface_temperature"],
        "year": [str(y) for y in range(1982, 2023)], "month": MONTHS, "time": ["00:00"],
        "area": BLACK_SEA, "data_format": "netcdf", "download_format": "unarchived"},
        os.path.join(RAW, "era5_sst_monthly_bs.nc"))
    fetch(c, "reanalysis-era5-pressure-levels-monthly-means", {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ["temperature"], "pressure_level": ["850"],
        "year": [str(y) for y in range(1982, 2023)], "month": MONTHS, "time": ["00:00"],
        "area": BLACK_SEA, "data_format": "netcdf", "download_format": "unarchived"},
        os.path.join(RAW, "era5_t850_monthly_bs.nc"))
    print("done")


if __name__ == "__main__":
    main()
