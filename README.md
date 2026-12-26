# Sea-Effect Snow in Türkiye ❄️

**Why does it snow so hard in Istanbul sometimes?**
Cold air blows over the warm Black Sea, picks up moisture, and drops it as snow on land. Scientists call this *sea-effect snow*. This project explains how it works, shows real numbers from published studies, and lets you play with it.

## Try it (no install)

| What | For whom | Link |
|---|---|---|
| ⛄ **Snow Day Board** | Kids and curious grown-ups. Move the dials and see if school closes, if the snowman stands, and if a snowball fight works. | [Open the board](https://cyamanlar.github.io/turkey-sea-effect-snow/snow-day-board.html) |
| 🧶 **New Year Snow Blanket** | Everyone. A knitted map of 81 provinces: every stitch is one possible weather. This year's forecast, the usual chance, a guessing game and a report card. Turkish and English. | [Open the blanket](https://cyamanlar.github.io/turkey-sea-effect-snow/new-year-snow.html) |
| 🎓 **Sea-Effect Snow Workshop** | Students. Eight short steps, a threshold lab and a quiz. | [Open the workshop](https://cyamanlar.github.io/turkey-sea-effect-snow/learning-screen.html) |

You can also open `snow-day-board.html` or `learning-screen.html` straight from this repo in any browser.

## What is inside

- `paper/article.md`: the article (English). Every claim is checked against published papers, and an evidence table says what was read and how closely.
- `figures/`: five figures made from the papers' numbers.
- `data/extremes.csv`: every number in the figures, with its source.
- `src/ml_pipeline.py`: a small machine-learning demo. It compares two simple rules with logistic regression and gradient boosting.
- `src/climate_trend.py` + `data/download_era5.py`: scripts that download real ERA5 data for Türkiye and compute climate trends.
- `snow-day-board.html`, `learning-screen.html`, `new-year-snow.html`: the interactive pages.
- `newyear/`: data, model and daily forecast behind the New Year map. Methods, scores and limits are in `newyear/METHODS.md`.

## Cool facts from the data

- In Istanbul, 94 % of sea-effect snow days had a sea-minus-air temperature gap of 13 °C or more.
- The Black Sea warmed about 0.5 °C per decade (1982-2020).
- Türkiye's air warmed about 0.4 to 0.5 °C per decade. Snow lasts fewer days below about 2000 m.

## Run it yourself

```bash
pip install -r requirements.txt
python src/figures.py        # redraw the figures
python src/ml_pipeline.py    # ML demo
```

For real climate trends you need a free [Copernicus CDS](https://cds.climate.copernicus.eu) account. Steps are in `data/README.md`.

## Real ERA5 results (11 Dec 2026)

`python data/download_era5.py`, then `python src/climate_trend.py` (output: `results/climate_trend.json`).
Data: ERA5-Land monthly means 1970–2022 over Türkiye (0.1°, 71 × 196 cells) and ERA5 Black Sea SST 1982–2022.

| Variable | Trend per decade (OLS / Theil-Sen) | Kendall p | Note |
|---|---|---|---|
| Türkiye-mean 2 m temperature | +0.39 / +0.39 °C | < 0.001 | Matches the published +0.4 °C/decade (Akyürek et al. 2023), so the data are handled correctly |
| Black Sea SST | +0.54 / +0.52 °C | < 0.001 | The sea warms faster than the air over land |
| Winter (DJF) snow depth, Türkiye mean | −0.95 / −0.98 cm | 0.053 | Decreasing, borderline significance |
| Annual precipitation | −12.5 / −10.0 mm | 0.17 | No significant trend |
| Winter (DJF) Black Sea SST − T850 (mean 9.8 °C) | −0.11 / −0.05 °C | 0.74 | No trend: in winter the air at 850 hPa warms about as fast as the sea |

**What it means for sea-effect snow.** Over the year the sea warms faster than the air over land, but the ingredient
that matters is the winter sea–air gap over the Black Sea (SST − T850), and that gap shows no trend (1982–2022): the
air at 850 hPa warms about as fast as the sea in winter. So the data do not support a simple "warmer sea, more
sea-effect snow" story. The winter-mean gap (9.8 °C) stays below the 13 °C threshold because monthly means smooth out
the cold-air outbreaks; the next step is 6-hourly data and the share of time with SST − T850 ≥ 13 °C.

**A negative result, kept on purpose.** The machine-learning step (gradient boosting: winter snow depth from temperature
and precipitation) has a holdout R² of −0.49, worse than simply using the average. With 53 winters, 13 test years and
a country-mean target this is expected. The output flags it (`ml_skill_flag`) and it is not used as evidence; it will be
retried with coastal grid cells and daily data.

## Be honest about the limits

- The ML demo uses **made-up (synthetic) data**. It shows how the method works, not real forecasting skill.
- The Snow Day Board is a **game**, not a weather forecast. Check the official warnings from MGM (Turkish State Meteorological Service).
- The Aegean and Mediterranean are covered less well, because the key papers could not be read in full.
- No published study projects future sea-effect snow for Türkiye, so the climate part shows past trends only.
- The real-data trends use monthly means; they say nothing yet about individual sea-effect events.

