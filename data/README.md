# Data plan (real-mode)

No real data is bundled. To run `src/ml_pipeline.py --csv your.csv` build a table with columns

`time, sst_c, t850_c, wind_kt, dir_sfc_deg, dir_850_deg, fetch_km, ml_km, event`

per coastal grid cell / station-region and 6-hourly time step.

| Need | Source |
|---|---|
| SST, T850, 10 m / 850 hPa wind | ERA5 reanalysis, Copernicus Climate Data Store (single + pressure levels) |
| Event label (`event`) | MGM station snowfall/observations, radar and satellite (e.g. MSG/MODIS) imagery |
| Fetch, mixed-layer proxy | derived from ERA5 wind direction + coastline geometry; boundary-layer height from ERA5 |

Label design is the hard part: define an event catalogue first (e.g. snowfall ≥ X cm/24 h at coastal stations with
north/north-east flow and SST−T850 above a loose pre-filter), then check it against satellite band signatures.


## Real ERA5 trends for Turkiye

1. `pip install cdsapi xarray netcdf4 scipy scikit-learn` and add your CDS key to `~/.cdsapirc`.
2. `python data/download_era5.py` (ERA5-Land 1970-2022, Black Sea SST 1982-2022).
3. `python src/climate_trend.py` writes `results/climate_trend.json`. Check that the Turkiye-mean temperature trend is close to the published +0.4 C/decade (Akyurek et al. 2023) before using any other number. Check the snow variable and its units in the file; ERA5-Land `sde` is depth in metres.
