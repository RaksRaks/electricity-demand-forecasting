# Electricity Demand Forecasting

A machine learning project for predicting hourly and daily electricity demand using historical consumption data.

## Overview

This project implements time-series forecasting models to predict electricity demand patterns. The solution combines classical machine learning approaches with deep learning techniques to provide accurate demand predictions that can support grid management and capacity planning decisions.

## Problem Statement

Accurate electricity demand forecasting is critical for power grid operators to ensure reliable supply, optimize generation scheduling, and reduce operational costs. This project predicts future electricity demand based on historical consumption patterns, weather conditions, and temporal features.

## Key Features

- Time-series analysis and visualization
- Feature engineering with lag variables and rolling statistics
- Multiple ML models: XGBoost, Random Forest, Linear Regression
- LSTM neural network for deep learning comparison
- Comprehensive model evaluation and comparison
- Production-ready prediction pipeline

## Technical Stack

- Python 3.8+
- Pandas, NumPy for data manipulation
- Scikit-learn for ML models
- XGBoost for gradient boosting
- TensorFlow/Keras for LSTM
- Matplotlib, Seaborn for visualization

## Project Structure

```
Electricity_Demand_Forecasting/
├── data/                   # Dataset storage
├── notebooks/              # Jupyter notebooks for exploration
├── src/                    # Source code
│   ├── data_processing.py
│   ├── feature_engineering.py
│   ├── models.py
│   └── evaluation.py
├── models/                 # Saved model files
├── results/                # Output predictions and metrics
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

1. Prepare your data in the data/ folder
2. Run feature engineering:
   ```bash
   python src/feature_engineering.py
   ```
3. Train models:
   ```bash
   python src/models.py
   ```
4. Evaluate results:
   ```bash
   python src/evaluation.py
   ```

## Model Performance

Models are evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)

## Results

The ensemble approach combining XGBoost and LSTM provides the most accurate predictions, with particular strength in capturing both short-term fluctuations and long-term trends.

## Business Impact

Accurate demand forecasting enables:
- Optimized generation scheduling
- Reduced operational costs
- Improved grid reliability
- Better capacity planning decisions

## Future Enhancements

- Real-time prediction API
- Weather data integration
- Multi-step ahead forecasting
- Automated model retraining pipeline

## License

MIT License
