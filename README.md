# Forecasting California's Hourly Net Load (CAISO, 2019–2025)

I built five machine-learning models in R (tidymodels) to forecast the California grid's hourly **net load** (demand minus wind and solar) a day ahead, using **61,368 hours** of federal grid and weather data.

**Headline results**

| Evaluation | Best model | RMSE | R² | Error cut vs. "same hour last week" |
|---|---|---|---|---|
| Random 75/25 split, stratified 5-fold CV | XGBoost (2,000 trees, depth 8, learning rate 0.1) | **1,062 MW** | **0.974** | **71%** |
| Hold out all of 2025, expanding-window CV by year | XGBoost (1,500 trees, depth 4, learning rate 0.03) | **1,613 MW** | **0.943** | **52%** |

Net load averages about 19,000 MW, so the 2025 model's typical miss (MAE 1,214 MW) is roughly 6% of an average hour, on a year it never saw.

The full write-up is [`final_project.pdf`](final_project.pdf) (34 pages), and the source is [`final_project.Rmd`](final_project.Rmd).

---

## The problem

Electricity has to be made at the same moment it's used, so the California Independent System Operator (CAISO) schedules power plants a day ahead. Wind and solar can't be turned up on demand, so what operators actually have to plan for is the **net load**:

```
net load = demand − solar generation − wind generation
```

All the solar California has built makes this harder. Net load now drops off at midday and ramps up hard at sunset (the "duck curve"). In my data, average net load at 1 PM fell **29%**, from 14,548 MW in 2019 to 10,356 MW in 2025.

![Average net load by hour of day, one line per year](images/duck_curve.png)

**Research question:** using only information available the day before, how accurately can I predict CAISO's net load for each hour, and which model does it best?

## Data

| Source | What it provides |
|---|---|
| U.S. Energy Information Administration, Form EIA-930 ([Hourly Electric Grid Monitor](https://www.eia.gov/electricity/gridmonitor/)), balancing authority CISO | Hourly demand, CAISO's day-ahead demand forecast, solar and wind generation |
| NOAA NCEI, Global Historical Climatology Network-hourly (GHCNh) v1 | Hourly temperature and dew point at 5 load-center airports (Fresno, San Jose, Long Beach, Ontario, San Diego); cloud cover and wind speed at 2 airports near major solar and wind farms (Bakersfield, Palmdale) |

`data_cleaning.R` combines **50 raw files** (1 EIA workbook and 49 NOAA station files) into one hourly table: 61,368 rows from 2019-01-01 through 2025-12-31 (UTC) and 30 columns. Every column is defined in [`codebook.txt`](codebook.txt).

**Data quality work**
- EIA publishes values exactly as it receives them, errors included (one December 2019 hour shows demand at 14 MW). I set demand below 70% of CAISO's own day-ahead forecast to missing (28 hours).
- A spike rule flags isolated one-hour jumps that differ from both neighboring hours in the same direction: more than 3,000 MW for demand and solar, 1,500 MW for wind, and 15 °F for temperature and dew point. Requiring the same direction keeps the real sunrise and sunset ramps.
- I removed physically impossible weather readings (there was a 227 °C reading at Fresno) and kept each station's observation closest to the end of each hour.
- I dropped the 174 hours (0.28%) with no valid outcome instead of imputing them, because I didn't want to train and grade the models on made-up values. The 2,971 rows (4.8%) missing at least one predictor get linear imputation inside the modeling recipe.

## Method

**No peeking at the answer.** The outcome's own parts (that day's demand, solar and wind) are never predictors. Lagged values go 48 hours back, since that's the most recent same hour a day-ahead forecaster has actually seen, and 168 hours back (same hour last week).

**24 predictors**, expanded to 61 model columns after dummy coding:
- Calendar: hour (24 levels), day of week, month, year, U.S. federal holiday flag
- Grid: CAISO day-ahead demand forecast; net load at 48 h and 168 h; solar and wind at 48 h
- Weather: temperature and dew point at 5 stations, cloud cover and wind speed at 2 stations

**Preprocessing** (tidymodels `recipe`, estimated inside each resample): linear imputation, dummy coding, normalization.

**Five models, tuned by grid search on RMSE**

| Model | Engine | Tuned hyperparameters | Grid size |
|---|---|---|---|
| Linear regression | `lm` | none | 1 |
| Elastic net | `glmnet` | penalty (10⁻³ to 10³), mixture | 100 |
| K-nearest neighbors | `kknn` | neighbors (5 to 45) | 5 |
| Random forest | `ranger` | mtry, trees, min_n | 12 |
| Boosted trees | `xgboost` | trees, learning rate, tree depth | 48 |

That's 166 configurations, each run under two validation designs (5 folds plus 4 yearly folds), for **1,494 resampled model fits**, run in parallel with `future` in [`model_tuning.R`](model_tuning.R).

**Two validation designs.** Neighboring hours are nearly identical, so random folds let a model train on 1 PM and get graded on 2 PM. I wanted to measure how much that inflates the accuracy:
1. **Random:** 75/25 train/test split and 5-fold CV, both stratified on net load.
2. **Time-ordered:** train on 2019–2024, test on all of 2025. Tuning uses an expanding window (`rsample::sliding_period`) that trains on every year up to *t* and validates on year *t+1* (validation years 2021–2024).

## Results

**Random 5-fold cross-validation**

| Model | CV RMSE (MW) | CV MAE (MW) | CV R² |
|---|---|---|---|
| Boosted trees | **1,130** | **815** | **0.970** |
| Random forest | 1,453 | 1,078 | 0.951 |
| Linear regression | 1,765 | 1,326 | 0.926 |
| Elastic net | 1,766 | 1,325 | 0.926 |
| K-nearest neighbors | 2,330 | 1,740 | 0.873 |

![Cross-validated RMSE of the best version of each model](images/cv_rmse_by_model.png)

It's not even close: boosted trees win by a wide margin. On the held-out 25% test set, the tuned boosted tree model scored **RMSE 1,062 MW, MAE 767 MW, R² 0.974**, with average bias of 2.4 MW. Repeating the same hour from last week scores 3,605 MW on the same hours, so the model cuts that error by **71%**.

**Random folds vs. forecasting a future year**

| Model | Random 5-fold CV RMSE | Time-ordered CV RMSE | Increase |
|---|---|---|---|
| Boosted trees | 1,130 | **1,637** | 45% |
| Random forest | 1,453 | 1,732 | 19% |
| Elastic net | 1,766 | 1,781 | 1% |
| Linear regression | 1,765 | 1,817 | 3% |
| K-nearest neighbors | 2,330 | 2,756 | 18% |

Every model did worse when it had to predict a year it had never seen, and the most flexible models lost the most. Retuned on 2019–2024 and scored on all of 2025, the best model (still boosted trees) reached **RMSE 1,613 MW, MAE 1,214 MW, R² 0.943**, a **52%** error cut against the "same hour last week" baseline (3,367 MW). That 2025 result landed within 24 MW of its time-ordered CV estimate, so the yearly folds predicted real future performance well. The random split, on the other hand, made the error look about a third smaller than it really is.

![Actual and predicted net load, one week of the 2025 test year](images/forecast_week_2025.png)

**What drives the forecast.** Net load two days earlier carries over 60% of the boosted model's total gain, followed by CAISO's day-ahead demand forecast, net load one week earlier, solar two days earlier, and Palmdale wind speed.

![Top 15 predictors by gain in the final boosted tree model](images/variable_importance.png)

**Other findings**
- Errors peak from 3 to 6 PM (about 1,600 MW RMSE), when solar output drops quickly, and are smallest from 2 to 5 AM (about 550 MW).
- CAISO's day-ahead demand forecast has drifted below EIA-reported demand every year, from +602 MW on average in 2019 to −1,672 MW in 2025. This drift, plus trees' inability to extrapolate past values seen in training, helps explain why the 2025 model underpredicts from July through December.
- Midday net load is about 1,880 MW higher under full overcast at Bakersfield than under clear skies in the same month.

**Limitations.** I used observed weather instead of weather forecasts, which gives the models an advantage a real day-ahead forecaster wouldn't have. EIA-930 solar also leaves out rooftop (behind-the-meter) solar, so the target is grid-level net load rather than the net demand CAISO publishes. Next, I'd switch to weather forecasts, add more stations near solar and wind farms, add sun angle as a predictor, and try flexible models that extrapolate better.

## Repository layout

```
├── final_project.Rmd        Full analysis and report source (EDA, modeling, evaluation)
├── final_project.pdf        Knitted report, 34 pages
├── data_cleaning.R          Raw EIA + NOAA files -> data/processed/
├── model_tuning.R           Tunes all 5 models under both validation designs -> models/
├── codebook.txt             Definition, units and cleaning rule for every column
├── final_project.Rproj      RStudio project
├── data/
│   ├── processed/           Cleaned hourly dataset (.csv and .rds) and data-quality flag counts
│   └── raw/                 Not included; see "Rebuilding from raw data"
├── models/                  Saved tuning results for every model and both designs
└── images/                  Figures used in this README (from the report)
```

## How to run

1. Clone the repo and open `final_project.Rproj` in RStudio.
2. Install the packages:
   ```r
   install.packages(c("tidyverse", "tidymodels", "glmnet", "kknn", "ranger", "xgboost",
                      "future", "corrplot", "naniar", "knitr", "rmarkdown",
                      "readxl", "lubridate", "timeDate"))
   ```
3. Knit `final_project.Rmd`. It reads the processed data and the saved tuning results in `models/`, checks that its split and folds match the saved ones, and refits only the two final boosted tree models, so you don't need the raw data or to rerun the tuning.

Optional, to reproduce everything from scratch:
- `model_tuning.R` reruns all 1,494 resampled fits. It took my computer hours, so don't run it unless you mean it.
- `data_cleaning.R` rebuilds `data/processed/` from the raw files below.

### Rebuilding from raw data

The raw files (hundreds of MB) aren't in this repo because of their size, but both sources are public:

1. **EIA-930:** from the [Hourly Electric Grid Monitor](https://www.eia.gov/electricity/gridmonitor/), download the balancing authority file for California Independent System Operator (CISO) and save it as `data/raw/CISO.xlsx`. The script reads the `Published Hourly Data` sheet.
2. **NOAA GHCNh:** from [NCEI's GHCNh data search](https://www.ncei.noaa.gov/access/search/data-search/global-historical-climatology-network-hourly), download the yearly pipe-delimited (`.psv`) files for 2019–2025 for stations USW00093193 (Fresno), USW00023293 (San Jose), USW00023129 (Long Beach), USW00003102 (Ontario), USW00023188 (San Diego), USW00023155 (Bakersfield) and USW00023182 (Palmdale), and put them in `data/raw/weather/`.

Then run `data_cleaning.R` from the project root.

## Tools

R · tidymodels (recipes, rsample, parsnip, tune, workflows, yardstick) · tidyverse · xgboost · ranger · glmnet · kknn · future · R Markdown

## Author

Ethan Roth, UC Santa Barbara, pursuing B.S. degrees in Statistics & Data Science and Electrical Engineering.
Originally built as the final project for PSTAT 131 (Statistical Machine Learning) at UCSB.

## References

1. U.S. Energy Information Administration. *Hourly Electric Grid Monitor* (Form EIA-930), balancing authority file for CISO. https://www.eia.gov/electricity/gridmonitor/
2. U.S. Energy Information Administration. *About the EIA-930 data.* https://www.eia.gov/electricity/930-content/about.html
3. NOAA National Centers for Environmental Information. *Global Historical Climatology Network-hourly (GHCNh), Version 1.*
4. Kuhn, M. and Wickham, H. (2020). *Tidymodels.* https://www.tidymodels.org
