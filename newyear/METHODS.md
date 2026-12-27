# New Year snow blanket: methods

Page: `new-year-snow.html`. Two separate questions for the centres of the 81 provinces of Türkiye:

- **FALL**: is snow seen falling on the day (00–24 UTC, 03:00–03:00 in Türkiye)?
- **GROUND**: does the satellite see snow on the ground at 00 UTC (03:00 in Türkiye)? For 1 January this is New Year's night.

## Idea

One statistical "translator" from weather to what people see, used twice:

1. learned on ERA5 weather against observations (perfect prognosis; [Marzban et al. 2006](https://doi.org/10.1175/MWR3088.1) show that this approach is biased when the forecast model differs from the training data, which is why we test and recalibrate below);
2. fed with 36 past winters it gives the usual chance; fed with the 50 members of today's ECMWF ensemble it gives this year's chance (mean of the 50 probabilities).

Climatology and forecast then share one definition and one scale. Published white-Christmas maps are climatologies ([Durre & Squires 2015](https://doi.org/10.1175/BAMS-D-15-00038.1)), who state that their statistics are not a forecast. Forecast sites for a white Christmas also exist. What we did not find in our search is a page that joins both on one calibrated scale for all provinces of Türkiye and draws the probability itself as stitches. The search was short, so this is not a claim to be first.

## Data

| Use | Source | Amount |
|---|---|---|
| Weather, past | ERA5 0.25° ([Hersbach 2020](https://doi.org/10.1002/qj.3803)), 26 Dec–5 Jan, 1990/91–2025/26 | 36 winters |
| Target GROUND | NOAA/NSIDC IMS 4 km daily snow map (G02156), 29 Dec–4 Jan, 2004/05–2025/26 | 914 province and district centres, 22 winters, 140,756 cases |
| Target FALL | NOAA GSOD snow flag, 29 Dec–4 Jan, 1990/91–2024/25 | 113 stations, 18,266 station days |
| Weather, this year | ECMWF open data, 50 members, 0.25°, 00 UTC | daily |
| Forecast test, FALL | Airport weather reports, Iowa Environmental Mesonet | 53 airports |

## Models

Penalised logistic regressions (C = 1). Temperature is moved from model height to place height with 6.5 °C/km.

- GROUND: snow water, snowfall of the last 24 and 72 h, temperature, heights, and a place effect shrunk towards zero (prior s.d. 0.7).
- FALL: snowfall, precipitation, temperature, their interaction, height.
- Rain is a third model on days without reported snow. The dry rest is split into sun and cloud by the forecast cloud cover; this split is a rule, not a tested model.

The ECMWF ensemble carries more snow on the ground than ERA5, so the GROUND forecast was too high. It is recalibrated with logit(p') = a + b·logit(p), fitted on 12 real forecasts of winter 2025/26.

## Results (`validation.json`)

Brier score (lower is better), skill against the usual chance of the same place, 95 % interval from resampling whole winters or whole runs.

| Test | Model | Usual chance | Skill |
|---|---|---|---|
| GROUND, past weather, winter left out, 81 centres | 0.080 | 0.141 | 0.43 (0.34 to 0.51) |
| FALL, past weather, winter left out | 0.041 | 0.087 | 0.53 (0.46 to 0.60) |
| GROUND, **real 6-day forecasts**, run left out, 81 centres | 0.079 | 0.108 | 0.26 (0.16 to 0.36) |
| same, before recalibration | 0.085 | 0.108 | 0.21 (0.05 to 0.33) |
| same, raw share of members with ≥ 3 mm snow water | 0.158 | 0.108 | −0.47 (−1.15 to −0.05) |
| same, "as it is today" | 0.133 | 0.108 | −0.23 (−0.56 to 0.17) |
| FALL, **real forecasts**, day 6, 53 airports | 0.078 | 0.118 | 0.34 (0.13 to 0.56) |

Machine-learning check: gradient boosting on the same weather variables scored 0.039 against 0.041 for FALL and 0.091 against 0.082 for GROUND (all places; it had no place effect, and without it the regression scored 0.095). The explainable model was kept. [Evin et al. 2021](https://doi.org/10.5194/npg-28-467-2021) also found that a complex method that won on past data lost its lead on operational forecasts.

Humidity check: [Jennings et al. 2018](https://doi.org/10.1038/s41467-018-03629-7) show that the rain–snow temperature depends on humidity. Adding relative humidity changed the FALL Brier score from 0.0405 to 0.0402 (95 % interval of the difference −0.0006 to −0.00005), too little to justify another input (`test_humidity.py`).

Lead time, GROUND, same 12 target days, 81 centres, recalibration of day 6 carried over: skill 0.26 (0.15 to 0.38) at 3 days, 0.26 (0.16 to 0.36) at 6 days, 0.22 (0.11 to 0.34) at 9 days. Skill does not rise towards the day, which suggests that the limit at 3 days is less the weather forecast than the step from grid snow to what the satellite sees in a city (12 cases are too few to be sure).

Change in time: the modelled chance of falling snow, averaged over the 81 centres, was 13.9 % in the first 18 winters and 15.7 % in the last 18; the 95 % interval of the difference is −6 to +10 points, so no change can be shown.

## Limits

- 22 satellite winters and one forecast winter (12 runs) are few. Neighbouring places and days are not independent.
- GROUND has no depth threshold. Counts with a 2.5 cm limit, or with missing snow depth taken as "no snow", are lower.
- ERA5 snow depth uses IMS below 1500 m from 2004 on ([Kouki et al. 2023](https://doi.org/10.5194/tc-17-5007-2023)), so predictor and target are not fully independent in the hindsight test. The real-forecast test does not share this for the forecast days, but its starting snow does.
- The FALL forecast was too low on average (11 % said, 16 % seen) and is not recalibrated: 92 snow reports are too few.
- The recalibration was fitted at 6 days ahead; it was tested at 3 and 9 days but not at 1 or 2 days. One short winter of training is a known weakness ([Nousu et al. 2019](https://doi.org/10.5194/npg-26-339-2019)).
- Rain, sun and cloud shares were not tested in real forecasts.
- Values belong to province centres, not to their mountains. Sea-effect snow bands are smaller than the grid.

## How the page shows chance

The card answers one question at a time: one large percentage, ten pictures and one sentence that say the same thing, and the usual chance for comparison. Reasons: icon arrays first, counts next and percentages last ([Gigerenzer et al. 2021](https://doi.org/10.1037/xge0000979)); uncertainty words settle at about age 9 ([Meder et al. 2021](https://doi.org/10.1111/tops.12564)); a chance should name its reference class ([Juanchich & Sirota 2018](https://doi.org/10.1080/20445911.2018.1553884)); adults decide better with explicit percentages ([Stephens et al. 2019](https://doi.org/10.5194/gc-2-101-2019)).

## Run

```bash
pip install -r requirements.txt eccodes numcodecs requests
python newyear/download_training.py CACHE     # about 28 GB read, a few minutes on a fast line
python newyear/verify_forecast.py CACHE       # last winter's real forecasts
python newyear/train.py CACHE                 # model.json, climatology.json, validation.json
python newyear/live.py                        # live.json; also run daily by GitHub Actions in December and January
```
