# Seasonality and Forecasting of Blood Pressure

Exam project for **Information Systems and Business Intelligence**, University of Naples Federico II.

| | |
|---|---|
| **University** | University of Naples Federico II (*Università degli Studi di Napoli Federico II*), Naples, Italy – [unina.it](https://www.unina.it) |
| **Course** | Information Systems and Business Intelligence (ISBI) |
| **Level** | Master's degree, 2nd year, 1st semester |
| **Academic year** | 2026/2027 |
| **Assignment** | Medical dataset, Assignment 1 – *Stagionalità e previsione della pressione arteriosa* |
| **Author** | Andrea Benfenati – Student ID DE9000124 |

> **Language note.** File names and this README are in English. The content of the notebook, dashboard, documentation and slides is in Italian, the language of the exam. See the [glossary](#glossary) for the abbreviations used in charts and tables.

## The problem

The outpatient clinic of a cardiology centre, which mainly follows patients with hypertension, wants to know **in which months to expect more patients with uncontrolled blood pressure**, so that it can plan recalls and check-ups.

Starting from 22 years of visits (January 2005 – October 2026), the project measures whether blood pressure is seasonal and forecasts the following 12 months (November 2026 – October 2027). A visit counts as *uncontrolled* when systolic pressure is ≥ 140 mmHg or diastolic pressure is ≥ 90 mmHg. After cleaning, the analysis covers **47,077 visits by 8,976 patients**.

## Main results

1. **Is blood pressure higher in winter than in summer?** Yes. Adjusted for age, sex, diabetes, first visit and trend, winter visits show +5.0 mmHg systolic, +2.7 mmHg diastolic and +11 percentage points of uncontrolled visits.
2. **Is seasonality the same across sex and age groups?** There is no demonstrable difference between men and women. For systolic pressure it grows with age, from about 3–5 mmHg under 60 to 8.6 mmHg over 80.
3. **Is long-term control improving?** No. For a comparable patient mix, the uncontrolled share rises by about 2.2 percentage points every 10 years.
4. **Which model forecasts best?** Prophet has the lowest error on all three series, 13–24% below the seasonal naïve. SARIMA was chosen for the final forecast because its residuals are close to white noise and the coverage of its intervals was checked.
5. **When should the clinic expect the highest uncontrolled share?** From October to March, at about 75–78%, against about 64% in June and July.

The data are observational: these are associations, not causal effects.

### Model comparison

Mean absolute error over 45 rolling forecast origins, 12 months ahead (lower is better):

| Model | Systolic (mmHg) | Diastolic (mmHg) | Uncontrolled (points) |
|---|---:|---:|---:|
| Seasonal naïve (baseline) | 2.20 | 1.38 | 5.79 |
| 12-month mean | 2.54 | 1.36 | 6.21 |
| Holt-Winters | 2.24 | 1.25 | 5.58 |
| **SARIMA** (used for the forecast) | 2.00 | 1.29 | 4.72 |
| **Prophet** (lowest error) | **1.92** | **1.15** | **4.38** |
| Gradient boosting on lags | 2.36 | 1.38 | 5.30 |

### Forecast, November 2026 – October 2027

![Forecast of systolic pressure, diastolic pressure and uncontrolled share, with 80% and 95% intervals](Sources/figure/16_forecast.png)

*From top to bottom: mean systolic pressure, mean diastolic pressure, share of uncontrolled visits. The thick orange line is the SARIMA forecast with its 80% and 95% intervals.*

## Repository structure

```text
.
├── README.md
├── Assignment_1_Medical.pdf          Assignment text
├── Feature Data Description.pdf      Data dictionary provided with the course
├── Documentation.pdf                 Full project documentation, chapter by chapter
├── Project_Presentation.pptx         Exam slides
└── Sources/
    ├── Notebook_activities_v6.ipynb  Full analysis, from raw data to forecast
    ├── Dashboard_medical_v4.py       Interactive Streamlit dashboard
    ├── figure/                       Charts saved by the notebook
    │   ├── 01_visits_per_month.png
    │   ├── 02_time_series.png
    │   ├── 03_seasonal_plot.png
    │   ├── 04_boxplot_by_month.png
    │   ├── 05_qqplot.png
    │   ├── 06_acf_pacf.png
    │   ├── 07_stl.png
    │   ├── 08_seasonal_profiles.png
    │   ├── 09_permutation_test.png
    │   ├── 10_monthly_profile_ci.png
    │   ├── 11_subgroups.png
    │   ├── 12_trend_composition.png
    │   ├── 13_holdout.png
    │   ├── 14_rolling.png
    │   ├── 15_sbp_diagnostics.png
    │   └── 16_forecast.png
    └── output/                       Tables saved by the notebook
        ├── visits_per_month.csv          Visits by year and month
        ├── monthly_series_by_group.csv   Monthly series: all, by sex, by age group
        ├── stl_components.csv            Observed, trend, seasonal and residual
        ├── forecast_12_months.csv        SARIMA forecast with 80% and 95% intervals
        └── results.json                  Key figures of the whole analysis
```

## Data

**The dataset is not included in this repository.** It contains anonymised clinical records and was provided to students for study purposes only.

To run the code you need the course file. It was distributed as `wincare_dataset_unico.csv`: rename it to `wincare_dataset_unified.csv` and place it in `Sources/`.

## How to run

Install the libraries (the project was run with Python 3.11):

```bash
pip install numpy pandas scipy matplotlib statsmodels scikit-learn prophet streamlit altair jupyter
```

**Notebook.** Open it from the `Sources` folder and run all cells. It also works on Google Colab, where it asks you to upload the dataset. A full run takes roughly 20 to 40 minutes, mostly for the rolling-origin validation and the tuning checks.

```bash
cd Sources
jupyter notebook Notebook_activities_v6.ipynb
```

**Dashboard.** It recomputes the series, components and forecast from the dataset, with filters by sex and age group.

```bash
cd Sources
streamlit run Dashboard_medical_v4.py --theme.base light --theme.primaryColor "#8B3A26"
```

The saved notebook outputs were produced with pandas 2.2.3, numpy 2.4.6, statsmodels 0.15.0 and Prophet 1.6.0. Other versions may change some decimals.

## Methods

- **Data preparation:** plausibility thresholds, sensitivity checks, interpolation of the 24 months with fewer than 30 visits
- **Exploration:** seasonal plots, boxplots by month, Q-Q plots, ACF and PACF
- **Seasonality:** STL and classical decomposition, block bootstrap, permutation test, regressions with patient-clustered errors and patient fixed effects
- **Stationarity:** ADF and KPSS tests
- **Models:** seasonal naïve, 12-month mean, Holt-Winters, SARIMA, SARIMAX with a 2020 step, Prophet, gradient boosting
- **Validation:** 24-month hold-out, 45 rolling origins, Diebold-Mariano and Ljung-Box tests, interval coverage

## Glossary

| Italian | English |
|---|---|
| PAS (*pressione arteriosa sistolica*) | Systolic blood pressure (SBP) |
| PAD (*pressione arteriosa diastolica*) | Diastolic blood pressure (DBP) |
| NC (*non controllati*) | Uncontrolled (≥ 140 or ≥ 90 mmHg) |
| *visite* | Visits |
| *fascia d'età* | Age group |
| *previsione* | Forecast |
| *osservata / stagionale / residuo* | Observed / seasonal / residual |
| *media 12 mesi* | 12-month mean |
| *IC 95%* | 95% interval |
