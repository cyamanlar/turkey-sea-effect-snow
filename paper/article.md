# Sea-Effect Snow Around Türkiye: Mechanism, Observed Extremes, Forecasting and Risk-Based Warning

*Draft v0.2, 10 December 2026. A source-validated review with a machine-learning forecasting framework. Every number is tied to a source in `data/extremes.csv` and to the evidence table in Section 0.*

## Abstract

Cold air crossing a warmer, unfrozen sea can produce intense, localized snowfall on the lee coast. In Türkiye this is documented mainly for the western Black Sea and Istanbul. This review (i) breaks the process into onset, boundary-layer transformation, organization and landfall; (ii) compares textbook thresholds, derived mostly for the Laurentian Great Lakes, with values measured in Turkish cases; (iii) collects the published extremes (maximum fresh snow in a day, sea-to-air temperature gap, event counts and durations); and (iv) sets out a probabilistic forecasting and risk framework in which machine learning is trained on physical ingredients and compared with a threshold-rule baseline. Published Turkish evidence is concentrated on Istanbul and the western Black Sea. For the Aegean and the Mediterranean coast, the peer-reviewed material read for this draft is too thin to support quantitative claims; they are treated as hypotheses.

---

## 0. Evidence status

Each source was checked at the level shown. "Abstract" means the abstract or a library record was read; "partial full text" means part of the paper body was read. No number in this paper comes from a source marked "not read".

| Source | Level read | Used for |
|---|---|---|
| Yavuz, Lupo, Fox, Deniz (2022). *Atmosphere* 13(5):657, doi:10.3390/atmos13050657 | abstract + partial full text (first ~100,000 of ~124,000 characters) | SES vs non-SES ΔT, fetch, shear, inversion, snow depth, SST, fluxes |
| Yavuz, Lupo, Fox, Deniz (2022). *Theor. Appl. Climatol.* 150:955–968, doi:10.1007/s00704-022-04213-2 | abstract | event catalogue: 95 events, types, duration, months |
| Yavuz, Deniz, Özdemir (2021). *Natural Hazards* 108:819–846, doi:10.1007/s11069-021-04707-8 | abstract | Jan 2012 vortex: 25.8 °C, 24 cm, 102 flights cancelled |
| Baltaci, Lemos Silva, Gomes (2021). *Int. J. Climatol.* 41(3):2017–2028, doi:10.1002/joc.6944 | library-record abstract (text partly garbled) | 111/14/4 episodes by wind sector, >17 °C for >10 cm days |
| Kindap (2010), Istanbul Feb 2005 event, MM5 simulation | institutional repository abstract; journal details to be confirmed | wind up to 19 m/s, shear <30°, fetch ~600 km, ΔT up to 14 °C |
| Istanbul WRF PBL sensitivity study, *Theor. Appl. Climatol.* (2024), doi:10.1007/s00704-024-05132-0 | partial full text; author list not retrieved | Feb 2015: ΔT 17–18 °C, latent flux 175–250 W m⁻², PBL scheme results |
| Ceylan & Özdemir (2025). *Natural Hazards* 121(15):17743–17766 | abstract | Feb 2021: SST 9.15 °C, T850 −8.76 °C, shear ≥ 60° |
| Deniz, Yavuz, Özdaş, Lupo, Fox (2023). *Int. J. Global Warming*, doi:10.1504/ijgw.2023.130134 | abstract | four extreme winters in 22 years; 0.5–1 m depth; SST trend |
| *Understanding the snow cover climatology over Turkey from ERA5-Land and MODIS*, *Geosciences* 13(10):311 (2023) | partial full text; authors not retrieved | national snow-cover context |
| UCAR COMET MetEd, ocean-effect snow topics | web training module | textbook ingredients and thresholds |
| MGM, MeteoUYARI documentation | web page | colour-coded warning levels |
| Patlakas et al. (2024), *Weather* (Jan 2022 eastern Mediterranean snowfall) | **not read** (publisher access refused) | further reading only |
| Demirtaş (2022, *Weather*; 2023, *Acta Geophys.*) | **not read** beyond a preview | further reading only |
| Winter-snowfall trend paper (*Int. J. Climatol.* / *Meteorol. Appl.*, 2020) | abstract; author and journal differ between the two records found | not used for numbers |

---

## 1. How it starts: ingredients

Sea-effect snow needs cold air over comparatively warm, ice-free water, a convective boundary layer deep enough to support cloud, enough fetch, and a flow organized enough to build bands. The training literature (UCAR MetEd) gives these guideline values, developed for the Great Lakes: sea–850 hPa temperature difference ≳ 13 °C; mixed layer ≳ 1 km; fetch ≳ 160 km for significant snow; low-level wind 15–20 kt; direction change in the mixed layer < 30°, with > 60° generally preventing bands.

The Turkish evidence mostly confirms the thermal criterion and loosens the shear criterion (Fig. 1):

- In the 2009–2018 Istanbul airport record, 94 % of sea-effect days had ΔT(sea–850 hPa) ≥ 13 °C. The mean was **17.6 °C**, against **12.2 °C** on snow days without sea effect (Yavuz et al. 2022, *Atmosphere*). ΔT is the strongest discriminator, but the non-SES mean sits close to 13 °C, so ΔT alone does not separate the classes.
- For daily snow depth above 10 cm in Istanbul, Baltaci et al. (2021) report ΔT above **17 °C**.
- Individual events: up to 14 °C in Feb 2005; 17–18 °C in Feb 2015; about 17.9 °C in Feb 2021 (computed here from the reported daily means 9.15 °C and −8.76 °C); **25.8 °C** at the core of the Jan 2012 vortex.
- Wind-direction change: Yavuz et al. (2022) use ≤ 60° between 850 hPa and the surface and find it in 71 % of SES versus 52 % of other snow events. The Feb 2021 case reports shear of at least 60° yet is analysed as sea-effect snow. The Great Lakes limit of 30° is therefore too strict as a hard rule for Istanbul.
- Fetch over the western Black Sea is roughly **400–600 km**, well above the 160 km textbook minimum.

![Fig. 1](../figures/fig1_temperature_gap.svg)

*Fig. 1. Sea-surface minus 850 hPa temperature in Turkish cases. Strips are context, not a ranking: studies use different levels and definitions. The dashed strip is computed here.*

## 2. How it forms

1. **Air-mass transformation.** Cold air gains sensible and latent heat. Yavuz et al. (2022) find heat fluxes 25–37 % higher and specific humidity 17.5–22.5 % lower (at three western Black Sea points) during sea-effect events than on other snow days; the 2024 WRF study gives latent heat flux of about 175–250 W m⁻² near the Bosphorus after frontal passage in Feb 2015.
2. **Capped convection.** Inversions between the surface and 500 hPa occurred in 79.5 % of SES events (vs 67.9 %), and in all radiosondes of the Jan 2012 vortex (surface to about 700 hPa). Cap height limits cloud depth.
3. **Organization.** Low directional change and moderate wind organize convection into bands; larger shear gives cellular or frontal-enhanced snow, as in Feb 2021 (inversion at 800 hPa on 14 Feb, 700 hPa on 15 Feb).
4. **Synoptic trigger.** Feb 2005: a persistent high over western Russia and a low over central-southern Türkiye. Feb 2015: a continental Arctic cold front moving south along about 30°E. Jan 2012: a low-pressure centre dominating the area. Baltaci et al. (2021): a surface high over continental Europe interacting with a low over the central Black Sea.
5. **Landfall.** Coastal convergence and orography release the snow. Event types differ (Section 4): bands over open sea, synoptic-scale systems, over-sea convergence and transition cases.

![Fig. 2](../figures/fig2_cross_section.svg)

*Fig. 2. Schematic cross-section. Annotations quote the Turkish studies above.*

## 3. Observed extremes in Türkiye

| Event | Quantity | Value | Source |
|---|---|---|---|
| Feb 2005, Istanbul | surface wind; ΔT; fetch | up to 19 m/s; up to 14 °C; ~600 km | Kindap 2010 |
| 30–31 Jan 2012, western Black Sea | maximum snow, İnebolu; ΔT core | 24 cm; 25.8 °C | Yavuz et al. 2021 |
| 30–31 Jan 2012 | impact | 102 flights cancelled by one carrier; shipping and road disruption | Yavuz et al. 2021 |
| 17–18 Feb 2015, Istanbul | ΔT; fetch; visibility | 17–18 °C; ~600 km; ~100 m | WRF study 2024 |
| 13–15 Feb 2021, Istanbul Airport | SST; T850 | 9.15 °C; −8.76 °C | Ceylan & Özdemir 2025 |
| 2009–2018, Istanbul airports | maximum daily fresh snow, SES | 35 cm (LTBA), 36 cm (LTFJ) | Yavuz et al. 2022 |
| 2009–2018, Istanbul airports | maximum daily fresh snow, non-SES | 7 cm, 13 cm | Yavuz et al. 2022 |
| 21st century, Istanbul | extreme winters; snow depth | 4 in 22 years; 0.5–1 m | Deniz et al. 2023 |

![Fig. 3](../figures/fig3_map_of_extremes.svg)

*Fig. 3. Schematic outline of Türkiye, not survey-grade, with the documented cases.*

![Fig. 5](../figures/fig5_snow_stacks.svg)

*Fig. 5. Stack heights drawn to scale at 4 px per cm. Daily fresh snowfall and snow depth are different measures.*

**National context.** ERA5-Land snow depth over Türkiye (1970–2022) reaches a maximum of 350 cm (country average 79 cm), and snow-cover duration is declining below 2,000 m, with weaker or no significant trend above. Those values describe mountain snowpack, not sea-effect events, and are given only to place coastal extremes in context. Deniz et al. (2023) identify the positive trend in SST anomalies as the most important factor behind four extreme winters in 22 years of the 21st century, which is consistent with the heat-flux sensitivity above but does not by itself establish attribution.

## 4. Event climatology

For 2009–2018, Yavuz et al. (2022, *TAC*) catalogue **95** sea-effect snow events over the western Black Sea: 36 Black Sea type, 24 synoptic, 23 over-sea convergence, 12 transition. Mean duration was 15.9 h (longest 59 h), most events fell in January (51) and the fewest in March (2), and no annual trend was found. For winters 1971–2006, Baltaci et al. (2021) count 111 north-easterly, 14 northerly and 4 north-westerly snowfall episodes at Istanbul.

![Fig. 4](../figures/fig4_event_catalogue.svg)

*Fig. 4. Event types and wind sectors.*

## 5. Forecasting

**Dynamical models.** Convection-permitting runs reproduce the synoptic setting but misplace bands. In the Feb 2015 WRF experiments the modelled band was displaced west and radar reflectivity overestimated (44–50 dBZ vs 28–37 dBZ observed); local-closure PBL schemes, notably MYNN, gave the best snow depth. The source text is internally inconsistent about the best microphysics scheme and about one date, so scheme-specific claims should be rechecked against the published version.

**Operational algorithm.** Yavuz et al. (2022, *Atmosphere*) propose a 12-item algorithm that scored 11/12 and 12/12 on three validation events. Three validation events are too few to estimate skill.

**Machine-learning layer (this repository).** Inputs are the physical ingredients (ΔT, wind speed, direction change, fetch, mixed-layer depth). Two threshold-rule baselines are compared: the textbook rule (shear ≤ 30°) and the Istanbul-informed rule (shear ≤ 60°). Models: logistic regression and gradient boosting. Validation is time-ordered; scores are ROC-AUC, Brier score, POD, FAR and CSI; permutation importance checks that the model recovers ΔT, fetch and shear.

> **Limitation.** `src/ml_pipeline.py` runs on **synthetic** data generated from the ingredients. It validates the code path only. Real skill requires ERA5 inputs and an event catalogue; the 95-event catalogue of Yavuz et al. is a natural labelled starting point if its event dates can be obtained.

## 6. Warning and risk

MGM issues colour-coded MeteoUYARI warnings based on the European MeteoAlarm scheme: green (none), yellow (potentially hazardous), orange (hazardous, damage likely), red (very hazardous). Levels depend on severity, frequency, area and duration, and MGM notes that 10 cm of snow can be minor in Erzurum and serious in Istanbul.

**Risk framing.** Risk = P(hazard exceeds threshold) × exposure × vulnerability. A cost–loss rule sets when to act: act when P > C/L. Exposure terms for a pilot study of Istanbul would include airports and ports (the 2012 event cancelled 102 flights; the 2015 event reduced visibility to about 100 m).

## 7. Aegean and Mediterranean

The January 2022 eastern Mediterranean snowfall and its SST sensitivity (Patlakas et al. 2024) and the Adriatic case of January 2017 (Demirtaş 2022) are the relevant analogues located in this search. Neither could be read in full, so no quantitative claim for the Aegean or the Turkish Mediterranean coast is made here. The first extension of this work is to read those papers and to analyse the Bozdağ/İzmir case of 3 May 2026 from the course project with the same indicators.

## 7b. Climate trend context

Measured trends, not projections:

| Quantity | Trend | Period | Source |
|---|---|---|---|
| Black Sea SST | +0.52 °C/decade | 1982-2020 (satellite) | Oceanology 2021, doi:10.1134/S0001437021060060 |
| Air temperature, Black/Azov region (40-48°N, 27-42°E) | +0.53 °C/decade | 1980-2020 (MERRA-2) | same |
| Turkey air temperature, 28 city stations | +0.52 °C/decade (0.28 Antakya to 0.69 Erzincan) | 1980-2022 | Şevgin & Öztürk 2024, Sci. Rep. |
| Turkey air temperature | +0.4 °C/decade | 1970-2022 (ERA5-Land) | Akyurek et al. 2023, Geosciences 13(10):311 |
| Snow depth | decline up to 10.23 cm/decade (maximum, not mean) | 1970-2022 | same |
| Annual precipitation | -13.6 mm/decade (mean; positive in the Eastern Black Sea and Kaçkar) | 1970-2022 | same |

Reading. The sea and the overlying air warmed at nearly the same rate, so the sea-minus-850 hPa temperature difference that drives sea-effect snow (section 1) has no obvious trend-driven change from these numbers alone; this is an inference from two rates, not a finding of the cited papers. Snow cover duration is declining mainly below 2000 m, and below 500 m the authors link it to a snow-to-rain shift; above 2000 m no significant trend was found. Deniz et al. (2023) relate a positive SST-anomaly trend to four extreme Istanbul winters in 22 years, which does not prove attribution.

Gap. No peer-reviewed projection of sea-effect snow frequency or intensity for Türkiye was found. The trend section must not be read as a forecast. Sakalli (2018, Black Sea SST to 2100) and a 2026 western Black Sea SST study (Water 18(11):1377) were located but not read.

## 8. Next steps

1. Obtain the event dates behind the 95-event catalogue and build ERA5 features for them.
2. Recalibrate ΔT, shear and fetch thresholds for the Black Sea with the labelled events, then test transfer to the Aegean.
3. Replace the synthetic demonstration with ERA5-based training and report POD, FAR, CSI and Brier score against both baselines.
4. Add SST-perturbation experiments (±2 °C) to quantify sensitivity for Turkish cases.
5. Complete the citation details flagged in Section 0.

## References

- Baltaci, H., Lemos Silva, M. C., Gomes, H. B. (2021). Climatological conditions of the Black Sea-effect snowfall events in Istanbul, Turkey. *Int. J. Climatol.* 41(3), 2017–2028. https://doi.org/10.1002/joc.6944
- Ceylan, M., Özdemir, E. T. (2025). Analysis of snowfall at Istanbul International Airport on 13–15 February 2021. *Natural Hazards* 121(15), 17743–17766. https://research.itu.edu.tr/en/publications/analysis-of-snowfall-at-istanbul-international-airport-on-1315-fe/
- Deniz, A., Yavuz, V., Özdaş, M., Lupo, A. R., Fox, N. I. (2023). Historical extreme winters of Istanbul: the factors that contributed to severe winters during the 20th and 21st centuries. *Int. J. Global Warming*. https://doi.org/10.1504/ijgw.2023.130134
- Kindap, T. (2010). A severe sea-effect snow episode over the city of Istanbul. https://research.itu.edu.tr/en/publications/a-severe-sea-effect-snow-episode-over-the-city-of-istanbul/
- Istanbul sea-effect snow PBL-scheme WRF study (2024). *Theor. Appl. Climatol.* https://link.springer.com/article/10.1007/s00704-024-05132-0
- MGM. MeteoUYARI. https://www.mgm.gov.tr/meteouyari/meteouyari-nedir.aspx
- Understanding the snow cover climatology over Turkey from ERA5-Land reanalysis data and MODIS snow cover frequency product (2023). *Geosciences* 13(10), 311. https://www.mdpi.com/2076-3263/13/10/311
- UCAR COMET MetEd. Ocean-effect snow, supporting topics. https://www.meted.ucar.edu/norlat/snow/ocean_effect_case/topics.php
- Yavuz, V., Deniz, A., Özdemir, E. T. (2021). Analysis of a vortex causing sea-effect snowfall in the western part of the Black Sea. *Natural Hazards* 108, 819–846. https://doi.org/10.1007/s11069-021-04707-8
- Yavuz, V., Lupo, A. R., Fox, N. I., Deniz, A. (2022). Statistical characteristics of sea-effect snow events over the western Black Sea. *Theor. Appl. Climatol.* 150, 955–968. https://doi.org/10.1007/s00704-022-04213-2
- Yavuz, V., Lupo, A. R., Fox, N. I., Deniz, A. (2022). Meso-scale comparison of non-sea-effect and sea-effect snowfalls, and development of prediction algorithm for megacity Istanbul airports in Turkey. *Atmosphere* 13(5), 657. https://doi.org/10.3390/atmos13050657

**Further reading (located, not read):**

- Patlakas, P. et al. (2024). The eastern Mediterranean extreme snowfall of January 2022: synoptic analysis and impact of sea-surface temperature. *Weather* 79. https://rmets.onlinelibrary.wiley.com/doi/10.1002/wea.4397
- Demirtaş, M. (2022). A lake-effect snowstorm over southern Europe with upstream blocking in early January 2017. *Weather*.
- Demirtaş, M. (2023). The high-impact sea-effect snowstorm of February 2020 over the southern Black Sea. *Acta Geophysica* 71. https://ui.adsabs.harvard.edu/abs/2023AcGeo..71.1361D/abstract
