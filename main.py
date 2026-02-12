"""
Main script for electricity demand forecasting.
"""

import pandas as pd
import numpy as np
from src.data_processing import load_data, handle_missing_values, add_temporal_features, split_data
from src.feature_engineering import prepare_features, get_feature_columns
from src.models import train_multiple_models


def main():
    """Run the complete forecasting pipeline."""
    
    print("="*60)
    print("Electricity Demand Forecasting Pipeline")
    print("="*60)
    
    # Load data
    print("\n1. Loading data...")
    # Replace with your actual data file
    # df = load_data('data/electricity_demand.csv')
    
    # For demonstration, create synthetic data
    dates = pd.date_range('2023-01-01', periods=8760, freq='h')
    demand = 1000 + 200 * np.sin(np.arange(8760) * 2 * np.pi / 24) + np.random.normal(0, 50, 8760)
    df = pd.DataFrame({'demand': demand}, index=dates)
    df.index.name = 'timestamp'
    
    print(f"Data shape: {df.shape}")
    
    # Handle missing values
    print("\n2. Handling missing values...")
    df = handle_missing_values(df)
    
    # Add temporal features
    print("\n3. Adding temporal features...")
    df = add_temporal_features(df)
    
    # Feature engineering
    print("\n4. Engineering features...")
    df = prepare_features(df, target_column='demand')
    
    # Split data
    print("\n5. Splitting data...")
    train_df, val_df, test_df = split_data(df)
    
    print(f"Train set: {train_df.shape}")
    print(f"Validation set: {val_df.shape}")
    print(f"Test set: {test_df.shape}")
    
    # Prepare features and target
    feature_cols = get_feature_columns(df, target_column='demand')
    
    X_train = train_df[feature_cols]
    y_train = train_df['demand']
    X_val = val_df[feature_cols]
    y_val = val_df['demand']
    X_test = test_df[feature_cols]
    y_test = test_df['demand']
    
    # Train models
    print("\n6. Training models...")
    models = train_multiple_models(X_train, y_train, X_val, y_val)
    
    # Select best model
    best_model_name = min(models.keys(), key=lambda k: models[k]['rmse'])
    best_model = models[best_model_name]['forecaster']
    
    print(f"\n{'='*60}")
    print(f"Best model: {best_model_name}")
    print(f"Validation RMSE: {models[best_model_name]['rmse']:.2f}")
    print(f"{'='*60}")
    
    # Test set evaluation
    print("\n7. Evaluating on test set...")
    test_predictions = best_model.predict(X_test)
    test_mae = np.mean(np.abs(y_test - test_predictions))
    test_rmse = np.sqrt(np.mean((y_test - test_predictions) ** 2))
    test_mape = np.mean(np.abs((y_test - test_predictions) / y_test)) * 100
    
    print(f"\nTest Set Metrics:")
    print(f"  MAE:  {test_mae:.2f}")
    print(f"  RMSE: {test_rmse:.2f}")
    print(f"  MAPE: {test_mape:.2f}%")
    
    # Feature importance
    print("\n8. Feature importance...")
    importance_df = best_model.get_feature_importance()
    if importance_df is not None:
        print("\nTop 10 most important features:")
        print(importance_df.head(10).to_string(index=False))
    
    # Save model
    print("\n9. Saving model...")
    import os
    os.makedirs('models', exist_ok=True)
    best_model.save('models/best_forecaster.pkl')
    
    print("\n" + "="*60)
    print("Pipeline complete!")
    print("="*60)


if __name__ == "__main__":
    main()
