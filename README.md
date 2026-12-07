# VN1 Weekly Sales Forecasting

## Project Overview

This project develops a statistical and machine learning forecasting framework for predicting weekly product sales across multiple warehouses.

The objective is to generate accurate 13-week-ahead sales forecasts using historical sales patterns, pricing information, calendar effects, and product-level characteristics.

The framework combines statistical time-series models with machine learning approaches to capture different aspects of sales behavior and improve forecasting performance through model selection and ensemble methods.

## Objectives

- Develop reliable 4-, 7-, 10-, and 13-week-ahead sales forecasts.
- Explore statistical and machine learning forecasting approaches.
- Incorporate price, calendar, and historical sales features.
- Evaluate model performance using time-based validation.
- Improve forecast accuracy through model selection and forecast combination.

## Dataset

The project uses weekly sales and price data from the [VN1 Forecasting – Accuracy Challenge (2024)](https://supchains.com/vn1-forecasting-competition/).

The original dataset, provided by [Flieber](https://www.flieber.com/), one of the competition sponsors, contains sales data from 46 e-vendors. Each time series represents a product in a warehouse, covering 11,171 products across 328 warehouses.

| Attribute | Description |
| --- | --- |
| E-vendors | 46 |
| Warehouses | 328 |
| Products | 11,171 |
| Forecast horizon | 13 weeks |
| Time frequency | Weekly |
| Forecasting unit | Product–Warehouse |

The data includes weekly sales observations and corresponding price information across product–warehouse combinations.

### Data Source & Acknowledgment

The dataset was made available through the **VN1 Forecasting – Accuracy Challenge (2024)**, organized by Nicolas Vandeput (SupChains). Sales data was provided by Flieber, one of the competition sponsors.

The original competition website provides the dataset, competition details, and scoring methodology.

**Source:** [VN1 Forecasting Competition – SupChains](https://supchains.com/vn1-forecasting-competition/)

This project is an independent implementation and analysis using the competition dataset. The forecasting models, feature engineering, validation experiments, and ensemble methodology presented here are part of this project.

## Methodology

### 1. Data Preparation

- Load and transform sales data from wide to long format.
- Construct historical and future forecasting grids.
- Prepare data for multiple forecasting horizons.
- Incorporate price information into the forecasting dataset.

### 2. Feature Engineering

The forecasting framework incorporates several feature groups:

- **Sales features:** Historical sales, lagged values, and rolling statistics.
- **Price features:** Historical price levels and price variation statistics.
- **Calendar features:** Week-based and other time-related characteristics.
- **Target encoding:** Aggregated historical sales information across relevant entity combinations.

Care is taken to ensure that features are constructed using information available at the forecast origin.

### 3. Forecasting Models

The project explores statistical and machine learning approaches to weekly sales forecasting.

**Statistical forecasting**

- AutoMFLES
- MSTL
- DynamicOptimizedTheta
- OptimizedTheta
- IMAPA
- ADIDA
- Seasonal Naive
- Other statistical forecasting specifications

**Machine learning and regression-based methods**

- LightGBM
- Lasso regression for forecast combination

Models are evaluated across different forecasting horizons to assess their relative strengths and limitations.

### LightGBM Forecasting Strategy

The LightGBM forecasting approach uses a direct forecasting strategy with horizon-specific models. Four separate models are trained using forecasting horizons of 4, 7, 10, and 13 weeks, respectively.

Each model generates predictions over its respective horizon, with only the corresponding forecast window retained for the final 13-week prediction:

- **Weeks 1–4:** Predictions from the 4-week model.
- **Weeks 5–7:** Predictions from the 7-week model.
- **Weeks 8–10:** Predictions from the 10-week model.
- **Weeks 11–13:** Predictions from the 13-week model.

This approach allows each model to be optimized for a specific forecasting horizon while combining their predictions into a complete 13-week forecast.

### 4. Model Evaluation

Model selection is based on the custom competition metric:


$$
\text{Score} = \frac{\sum_i |y_i - \hat{y}_i| + \left|\sum_i (y_i - \hat{y}_i)\right|}{\sum_i y_i}
$$



The metric combines absolute forecast errors with an aggregate bias penalty, accounting for both individual prediction accuracy and overall forecast bias.

Validation follows a time-based approach to preserve the chronological structure of the forecasting problem.

### 5. Ensemble Forecasting

Forecast combinations are explored to leverage complementary model performance.

The final ensemble combines LightGBM and AutoMFLES forecasts using the following weights:

| Model | Weight |
| --- | ---: |
| LightGBM | 0.40 |
| AutoMFLES (52-week seasonality, 13-week horizon) | 0.60 |

These weights were selected based on Phase 1 forecasting performance. The combination was subsequently evaluated in Phase 2.

## Competition Results

The final forecasting ensembles achieved the following competition results.

### Phase 1

| Model | Score | MAE | Bias |
| --- | ---: | ---: | ---: |
| ensemble_10 | 0.531829 | 0.502792 | -0.029037 |

### Phase 2

| Model | Score | MAE | Bias |
| --- | ---: | ---: | ---: |
| **Final ensemble** | **0.484676** | **0.479526** | **0.005149** |
| LightGBM | 0.545946 | 0.500530 | -0.045416 |
| AutoMFLES (52-week, 13-week horizon) | 0.561809 | 0.517559 | 0.044250 |

The Phase 2 ensemble outperformed both individual component models, achieving an approximately 11.2% lower competition score than LightGBM and a 13.7% lower score than AutoMFLES.

Compared with Phase 1, the Phase 2 final ensemble achieved an approximately 8.9% reduction in the competition score. Its aggregate bias also moved closer to zero.

## Repository Structure

```text
VN1-Weekly-Sales-Forecasting/
│
├── data/
│   ├── raw_data/
│   └── processed_data/
│
├── features/
│
├── models/
│
├── predictions/
│
├── notebooks/
│   ├── 01_feature_engineering.ipynb
│   ├── 02_statistical_forecasting.ipynb
│   ├── 03_lightgbm_forecasting.ipynb
│   └── 04_model_ensembling.ipynb
│
├── README.md
└── .gitignore
```

### Directory Descriptions

| Directory | Purpose |
| --- | --- |
| `data/raw_data/` | Original sales and price datasets. |
| `data/processed_data/` | Processed datasets, intermediate outputs, and individual model forecasts. |
| `features/` | Engineered forecasting features and target encodings. |
| `models/` | Saved statistical and machine learning models. |
| `predictions/` | Final ensemble predictions for Phase 1 and Phase 2. |
| `notebooks/` | Data preparation, statistical forecasting, LightGBM modelling, and ensemble development. |

## Technologies

- **Python** – Main programming language.
- **Pandas & NumPy** – Data manipulation and numerical computation.
- **StatsForecast** – Statistical time-series forecasting.
- **LightGBM** – Gradient boosting for sales forecasting.
- **Scikit-learn** – Regression, model selection, and validation.
- **Matplotlib & Seaborn** – Exploratory analysis and visualization.

## Reproducibility

1. Clone the repository.
2. Ensure the required Python libraries are installed.
3. Place the input datasets in the designated `data/raw_data/` directory.
4. Execute the notebooks in numerical order.
5. Generate individual model forecasts and evaluate their performance.
6. Run the model ensembling notebook to generate the final predictions.

The project uses Python and the libraries listed in the Technologies section.

## Key Takeaways

The project investigates how statistical forecasting methods and machine learning models can complement each other in a high-dimensional, multi-series sales forecasting problem.

The results demonstrate the value of combining complementary forecasting approaches. In particular, the Phase 2 ensemble achieved better performance than either of its individual component models, with improvements in both forecast accuracy and aggregate bias.

## Future Improvements

- Further investigate horizon-specific ensemble weights.
- Explore additional price and demand interaction features.
- Assess forecast stability across different evaluation periods.
- Investigate alternative approaches to handling intermittent and volatile demand.

---

**Project focus:** Multi-series demand forecasting, time-series modelling, feature engineering, model evaluation, and ensemble learning.
