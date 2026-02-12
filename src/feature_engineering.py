"""
Feature engineering for electricity demand forecasting.
"""

import pandas as pd
import numpy as np


def create_lag_features(df, column='demand', lags=[1, 2, 3, 24, 48, 168]):
    """
    Create lag features for time series forecasting.
    
    Args:
        df: Input DataFrame
        column: Column to create lags for
        lags: List of lag periods (in hours)
        
    Returns:
        DataFrame with lag features
    """
    df = df.copy()
    
    for lag in lags:
        df[f'{column}_lag_{lag}'] = df[column].shift(lag)
    
    return df


def create_rolling_features(df, column='demand', windows=[3, 6, 12, 24]):
    """
    Create rolling window statistics.
    
    Args:
        df: Input DataFrame
        column: Column to calculate rolling stats for
        windows: List of window sizes (in hours)
        
    Returns:
        DataFrame with rolling features
    """
    df = df.copy()
    
    for window in windows:
        # Rolling mean
        df[f'{column}_rolling_mean_{window}'] = df[column].rolling(
            window=window, min_periods=1
        ).mean()
        
        # Rolling standard deviation
        df[f'{column}_rolling_std_{window}'] = df[column].rolling(
            window=window, min_periods=1
        ).std()
        
        # Rolling min and max
        df[f'{column}_rolling_min_{window}'] = df[column].rolling(
            window=window, min_periods=1
        ).min()
        
        df[f'{column}_rolling_max_{window}'] = df[column].rolling(
            window=window, min_periods=1
        ).max()
    
    return df


def create_difference_features(df, column='demand', periods=[1, 24]):
    """
    Create difference features to capture changes.
    
    Args:
        df: Input DataFrame
        column: Column to calculate differences for
        periods: List of difference periods
        
    Returns:
        DataFrame with difference features
    """
    df = df.copy()
    
    for period in periods:
        df[f'{column}_diff_{period}'] = df[column].diff(period)
    
    return df


def create_interaction_features(df):
    """
    Create interaction features between temporal variables.
    
    Args:
        df: Input DataFrame with temporal features
        
    Returns:
        DataFrame with interaction features
    """
    df = df.copy()
    
    if 'hour' in df.columns and 'is_weekend' in df.columns:
        df['hour_weekend'] = df['hour'] * df['is_weekend']
    
    if 'hour' in df.columns and 'month' in df.columns:
        df['hour_month'] = df['hour'] * df['month']
    
    return df


def prepare_features(df, target_column='demand'):
    """
    Complete feature engineering pipeline.
    
    Args:
        df: Input DataFrame
        target_column: Name of the target variable
        
    Returns:
        DataFrame with all engineered features
    """
    print("Creating lag features...")
    df = create_lag_features(df, column=target_column)
    
    print("Creating rolling features...")
    df = create_rolling_features(df, column=target_column)
    
    print("Creating difference features...")
    df = create_difference_features(df, column=target_column)
    
    print("Creating interaction features...")
    df = create_interaction_features(df)
    
    # Drop rows with NaN values created by feature engineering
    df = df.dropna()
    
    print(f"Feature engineering complete. Shape: {df.shape}")
    
    return df


def get_feature_columns(df, target_column='demand'):
    """
    Get list of feature columns excluding the target.
    
    Args:
        df: Input DataFrame
        target_column: Name of the target variable
        
    Returns:
        List of feature column names
    """
    exclude_cols = [target_column]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    return feature_cols


if __name__ == "__main__":
    print("Feature engineering module loaded successfully")
    print("Available functions:")
    print("  - create_lag_features()")
    print("  - create_rolling_features()")
    print("  - create_difference_features()")
    print("  - create_interaction_features()")
    print("  - prepare_features()")
    print("  - get_feature_columns()")
