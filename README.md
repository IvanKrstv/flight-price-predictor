<div align="center">

# ✈️ Flight Price Predictor

**How much will this flight cost? Predicting airline ticket prices from ~300,000 real bookings with machine learning.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-189FDD)
![pandas](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

### 🏆 Final model: XGBoost · R² = 0.989 · 75% lower error than the baseline

</div>

---

## 📌 Overview

Flight prices look random: the same seat can cost three times more depending on when you book it. This project shows that they are not. Using airline, route, class, stops, duration and the number of days before departure, the final model predicts the price of a ticket it has never seen with an **average error of about ₹1,140**.

Three regression models are trained and compared, from a simple baseline to gradient boosting:

| Model | Type | Role |
|---|---|---|
| **Linear Regression** | Linear | Baseline |
| **Random Forest** | Bagging ensemble | Strong non-linear model |
| **XGBoost** | Gradient boosting ensemble | Final model |

## 📊 Results

All models are evaluated with the same **5-fold cross-validation** on the training set, then tested **once** on a held-out test set of 59,588 tickets.

| Model | CV MAE | CV RMSE | CV R² | **Test MAE** | **Test RMSE** | **Test R²** |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression | 4,516 | 6,809 | 0.910 | 4,525 | 6,841 | 0.909 |
| Random Forest | 1,220 | 2,753 | 0.985 | 1,171 | 2,688 | 0.986 |
| **XGBoost** | **1,211** | **2,470** | **0.988** | **1,142** | **2,359** | **0.989** |

<p align="center">
  <img src="images/predicted_vs_real.png" alt="Real vs. predicted prices for the three models" width="100%">
</p>

> Each point is one test ticket. A perfect model puts every point on the dashed line. Linear Regression squeezes all Business tickets into one flat band and even predicts **negative prices** for cheap Economy tickets. The tree ensembles follow the real prices closely in both classes.

## 💡 Key insights

- **Class is everything... almost.** Business tickets cost **~9× more** than Economy (median ₹53,000 vs. ₹5,800). Class alone accounts for ~80% of the feature importance in both tree models.
- **Last-minute bookings are expensive.** The median Economy price triples in the last two weeks before departure, from ~₹5,000 to ~₹14,000 one day before the flight. This non-linear jump is exactly what a linear model cannot capture.
- **Boosting beats bagging on the hard cases.** XGBoost lowers RMSE by 12% compared to Random Forest, but MAE by only 2.5%. It mainly fixes the **large errors** on expensive Business tickets.
- **Tree depth matters most.** Across the random search, every XGBoost combination with `max_depth=12` lands in the top 8 and every one with the default `max_depth=6` in the bottom 7.

<p align="center">
  <img src="images/days_left.png" alt="Median price vs. days left before departure" width="100%">
</p>

<p align="center">
  <img src="images/feature_importance.png" alt="Top 10 features for Random Forest and XGBoost" width="100%">
</p>

## ⚙️ Pipeline

```mermaid
flowchart LR
    A[Raw data<br/>300,153 flights] --> B[Cleaning<br/>drop IDs & 2,213 duplicates]
    B --> C[Exploration<br/>price by class, days left,<br/>airline, stops, route]
    C --> D[Encoding<br/>ordinal + one-hot]
    D --> E[Stratified split<br/>80% train / 20% test]
    E --> F[5-fold CV +<br/>RandomizedSearchCV]
    F --> G[Linear Regression]
    F --> H[Random Forest]
    F --> I[XGBoost]
    G & H & I --> J[Final evaluation<br/>on test set]
```

**Methodology highlights**

- 🧹 **Clean data handling:** 2,213 duplicate rows removed so the same ticket cannot appear in both train and test.
- 🔢 **Encoding:** `class` and `stops` encoded as ordinal values, all other categories one-hot encoded with `drop_first=True` to avoid the dummy variable trap.
- 🔒 **No data leakage:** the test set is used only once, at the very end. For Linear Regression, scaling sits inside a `Pipeline` so it is fitted only on the training folds.
- 🔁 **Fair comparison:** every model uses the same `KFold(5, shuffle=True, random_state=42)` and the same metrics (MAE, RMSE, R²).
- 🎯 **Hyperparameter tuning:** `RandomizedSearchCV` refitted on RMSE, with train vs. validation scores tracked to check for overfitting.

## 📁 Project structure

```
flight-price-predictor/
├── data/
│   ├── Clean_Dataset.csv          # cleaned dataset used for modelling
│   ├── economy.csv                # raw Economy tickets (original source)
│   └── business.csv               # raw Business tickets (original source)
├── images/                        # figures used in this README
├── src/flight_price_predictor/
│   └── notebook.ipynb             # full analysis: exploration → models → comparison
├── LICENSE                        # MIT license
├── pyproject.toml                 # dependencies
└── uv.lock                        # pinned versions for reproducibility
```

## 🚀 Getting started

The project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# 1. Clone the repository
git clone https://github.com/IvanKrstv/flight-price-predictor.git
cd flight-price-predictor

# 2. Install the dependencies (creates a .venv with Python 3.13)
uv sync

# 3. Open the notebook
uv run --with jupyter jupyter lab src/flight_price_predictor/notebook.ipynb
```

You can also open the notebook in VS Code or PyCharm and select the `.venv` interpreter as the kernel. Running all cells takes a few minutes, mostly for the hyperparameter searches.

## 📚 Dataset

[**Flight Price Prediction**](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction) on Kaggle: ~300,000 one-way flights between six major Indian cities (Delhi, Mumbai, Bangalore, Kolkata, Hyderabad, Chennai), scraped from the booking platform EaseMyTrip. Prices are in Indian rupees (₹).

| Feature | Description |
|---|---|
| `airline` | One of 6 airlines |
| `source_city` / `destination_city` | Departure and arrival city |
| `departure_time` / `arrival_time` | Time of day (e.g. Morning, Night) |
| `stops` | zero, one, two or more |
| `class` | Economy or Business |
| `duration` | Flight duration in hours |
| `days_left` | Days between booking and departure (1–49) |
| `price` | **Target:** ticket price in ₹ |

## 🔭 Limitations & future work

- The most expensive tickets (above ~₹90,000) are underpriced, because there are very few of them to learn from.
- The best XGBoost hyperparameters sit at the edge of the searched ranges, so a wider search could improve the model further.
- The data covers only Indian domestic flights booked up to 49 days ahead, so the model should not be expected to generalize to other markets.

---

<div align="center">

Built as a project for the **Introduction to Machine Learning** university course · Released under the [MIT License](LICENSE).

⭐ If you found this interesting, consider giving the repo a star!

</div>
