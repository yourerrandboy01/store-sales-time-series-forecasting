# Daily & Weekly Store Sales Time-Series Forecasting

A time-series forecasting project predicting daily and weekly store sales from historical retail transaction records using lag, rolling, and calendar features compared against a seasonal baseline[cite: 12, 13, 14].

---

## Dataset & Pipeline Overview
* **Dataset:** Store Sales Time-Series Forecasting (`t4tiana/store-sales-time-series-forecasting`) loaded via Hugging Face[cite: 11].
* **Raw Records:** **3,000,888** rows across 6 columns (`id`, `date`, `store_nbr`, `family`, `sales`, `onpromotion`)[cite: 11].
* **Cleaned Daily Series:** **1,674** days (`2013-01-15` to `2017-08-15`) after date parsing, non-negative sales enforcement, calendar reindexing/interpolation, and lag/rolling feature engineering[cite: 12].
* **Validation Split:** Chronological holdout using the **last 30 days** (`Jul 17`–`Aug 15, 2017`) as the test set to avoid data leakage[cite: 13, 14].

---

## Features & Modeling Approach
* **Calendar Features:** `day_of_week`, `month`, `is_weekend`[cite: 12].
* **Historical Lag & Rolling Features:** `lag_1`, `lag_7`, `lag_14`, `rolling_mean_7`, `rolling_mean_14`, plus `total_promo`[cite: 12].
* **Baseline vs. Model:** Compared a **Lag-7 Baseline** (last week's sales on the same day of week) against a **Random Forest Regressor** (`n_estimators=200`) evaluated on **MAE** and **RMSE**[cite: 13].

---

## Model Performance (30-Day Test Window)

| Model | MAE | RMSE |
| :--- | :---: | :---: |
| **Baseline (Lag-7)** | `81,283.79` | `113,781.60` |
| **Random Forest Regressor** | **`52,548.31`** | **`76,764.94`** |

Random Forest reduced Mean Absolute Error (MAE) by **~35.3%** (`~52.5K` vs. `~81.3K`) compared to the Lag-7 baseline[cite: 13, 14].

---

## Visual Output
![Daily and Weekly Store Sales Forecast](daily_and_weekly_sales_forecast.png)

* **Top Chart:** Daily actual vs. predicted sales across the 30-day test window with shaded prediction error.
* **Bottom Chart:** Weekly total sales comparison (`Week of Jul 17` through `Week of Aug 14`) for quick business readability[cite: 14].

---

## Tech Stack
* **Platform:** Google Colab
* **Libraries:** `datasets` (Hugging Face), `pandas`, `numpy`, `scikit-learn`, `matplotlib`[cite: 11]
