# Sea-Effect Snow in Türkiye ❄️

**Why does it snow so hard in Istanbul sometimes?**
Cold air blows over the warm Black Sea, picks up moisture, and drops it as snow on land. Scientists call this *sea-effect snow*. This project explains how it works, shows real numbers from published studies, and lets you play with it.

## Try it (no install)

| What | For whom | Link |
|---|---|---|
| ⛄ **Snow Day Board** | Kids and curious grown-ups. Move the dials and see if school closes, if the snowman stands, and if a snowball fight works. | [Open the board](https://cyamanlar.github.io/turkey-sea-effect-snow/snow-day-board.html) |
| 🎓 **Sea-Effect Snow Workshop** | Students. Eight short steps, a threshold lab and a quiz. | [Open the workshop](https://cyamanlar.github.io/turkey-sea-effect-snow/learning-screen.html) |

You can also open `snow-day-board.html` or `learning-screen.html` straight from this repo in any browser.

## What is inside

- `paper/article.md`: the article (English). Every claim is checked against published papers, and an evidence table says what was read and how closely.
- `figures/`: five figures made from the papers' numbers.
- `data/extremes.csv`: every number in the figures, with its source.
- `src/ml_pipeline.py`: a small machine-learning demo. It compares two simple rules with logistic regression and gradient boosting.
- `src/climate_trend.py` + `data/download_era5.py`: scripts that download real ERA5 data for Türkiye and compute climate trends.
- `snow-day-board.html`, `learning-screen.html`: the two interactive pages.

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

## Be honest about the limits

- The ML demo uses **made-up (synthetic) data**. It shows how the method works, not real forecasting skill.
- The Snow Day Board is a **game**, not a weather forecast. Check the official warnings from MGM (Turkish State Meteorological Service).
- The Aegean and Mediterranean are covered less well, because the key papers could not be read in full.
- No published study projects future sea-effect snow for Türkiye, so the climate part shows past trends only.

