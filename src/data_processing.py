"""
Data processing utilities for electricity demand forecasting.
"""

import pandas as pd
import numpy as np
from datetime import datetime


def load_data(filepath):
    """
    Load electricity demand data from CSV file.
    
    Args:
        filepath: Path to the data file
        
    Returns:
        DataFrame with parsed datetime index
    """
    df = pd.read_csv(filepath, parse_dates=['timestamp'])
    df.set_index('timestamp', inplace=True)
    df.sort_index(inplace=True)
    return df


def handle_missing_values(df):
    """
    Handle missing values in the dataset.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with missing values handled
    """
    # Forward fill for short gaps (up to 3 hours)
    df_filled = df.ffill(limit=3)
    
    # Interpolate remaining gaps
    df_filled = df_filled.interpolate(method='time')
    
    # Drop any remaining NaN values
    df_filled = df_filled.dropna()
    
    return df_filled


def remove_outliers(df, column='demand', threshold=3):
    """
    Remove outliers using z-score method.
    
    Args:
        df: Input DataFrame
        column: Column name to check for outliers
        threshold: Z-score threshold
        
    Returns:
        DataFrame with outliers removed
    """
    z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
    df_clean = df[z_scores < threshold].copy()
    return df_clean


def add_temporal_features(df):
    """
    Add time-based features to the dataset.
    
    Args:
        df: Input DataFrame with datetime index
        
    Returns:
        DataFrame with additional temporal features
    """
    df = df.copy()
    
    # Extract time components
    df['hour'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek
    df['day_of_month'] = df.index.day
    df['month'] = df.index.month
    df['quarter'] = df.index.quarter
    df['year'] = df.index.year
    
    # Cyclical encoding for hour and day of week
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Weekend indicator
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    return df


def split_data(df, train_ratio=0.7, val_ratio=0.15):
    """
    Split data into train, validation, and test sets.
    
    Args:
        df: Input DataFrame
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    return train_df, val_df, test_df


if __name__ == "__main__":
    # Example usage
    print("Data processing module loaded successfully")
    print("Available functions:")
    print("  - load_data()")
    print("  - handle_missing_values()")
    print("  - remove_outliers()")
    print("  - add_temporal_features()")
    print("  - split_data()")
