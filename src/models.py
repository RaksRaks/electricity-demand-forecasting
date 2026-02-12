"""
Machine learning models for electricity demand forecasting.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
import joblib


class DemandForecaster:
    """Base class for demand forecasting models."""
    
    def __init__(self, model_type='xgboost'):
        """
        Initialize the forecaster.
        
        Args:
            model_type: Type of model ('linear', 'random_forest', 'xgboost')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the appropriate model based on model_type."""
        if self.model_type == 'linear':
            self.model = LinearRegression()
        elif self.model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'xgboost':
            self.model = XGBRegressor(
                n_estimators=100,
                max_depth=7,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def fit(self, X_train, y_train):
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training target
        """
        self.feature_names = X_train.columns.tolist()
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train model
        print(f"Training {self.model_type} model...")
        self.model.fit(X_train_scaled, y_train)
        print("Training complete")
    
    def predict(self, X):
        """
        Make predictions.
        
        Args:
            X: Features for prediction
            
        Returns:
            Array of predictions
        """
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        return predictions
    
    def get_feature_importance(self):
        """
        Get feature importance scores.
        
        Returns:
            DataFrame with feature names and importance scores
        """
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            })
            importance_df = importance_df.sort_values('importance', ascending=False)
            return importance_df
        else:
            print("Feature importance not available for this model type")
            return None
    
    def save(self, filepath):
        """Save the model to disk."""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_type': self.model_type
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath):
        """Load a saved model from disk."""
        model_data = joblib.load(filepath)
        forecaster = cls(model_type=model_data['model_type'])
        forecaster.model = model_data['model']
        forecaster.scaler = model_data['scaler']
        forecaster.feature_names = model_data['feature_names']
        print(f"Model loaded from {filepath}")
        return forecaster


def train_multiple_models(X_train, y_train, X_val, y_val):
    """
    Train multiple models and compare performance.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_val: Validation features
        y_val: Validation target
        
    Returns:
        Dictionary of trained models
    """
    models = {}
    model_types = ['linear', 'random_forest', 'xgboost']
    
    for model_type in model_types:
        print(f"\n{'='*50}")
        print(f"Training {model_type} model")
        print('='*50)
        
        forecaster = DemandForecaster(model_type=model_type)
        forecaster.fit(X_train, y_train)
        
        # Validation predictions
        val_predictions = forecaster.predict(X_val)
        
        # Calculate metrics
        mae = np.mean(np.abs(y_val - val_predictions))
        rmse = np.sqrt(np.mean((y_val - val_predictions) ** 2))
        mape = np.mean(np.abs((y_val - val_predictions) / y_val)) * 100
        
        print(f"\nValidation Metrics:")
        print(f"  MAE:  {mae:.2f}")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  MAPE: {mape:.2f}%")
        
        models[model_type] = {
            'forecaster': forecaster,
            'mae': mae,
            'rmse': rmse,
            'mape': mape
        }
    
    return models


if __name__ == "__main__":
    print("Models module loaded successfully")
    print("Available classes:")
    print("  - DemandForecaster")
    print("\nAvailable functions:")
    print("  - train_multiple_models()")
