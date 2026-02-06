import numpy as np
from typing import Union, Tuple


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Symmetric Mean Absolute Percentage Error (SMAPE)
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
    
    Returns:
        SMAPE value in percentage (0-200)
    """
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    # Avoid division by zero
    mask = denominator != 0
    smape_values = np.abs(y_pred - y_true) / denominator
    smape_values = smape_values[mask]
    
    return np.mean(smape_values) * 100


def smape_from_log(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    """
    Calculate SMAPE on original scale from log-transformed predictions
    
    Args:
        y_true_log: Log-transformed ground truth
        y_pred_log: Log-transformed predictions
    
    Returns:
        SMAPE value in percentage
    """
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    return smape(y_true, y_pred)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error"""
    return np.mean(np.abs(y_true - y_pred))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error"""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, 
                        target_transform: str = None) -> dict:
    """
    Evaluate predictions with multiple metrics
    
    Args:
        y_true: Ground truth
        y_pred: Predictions
        target_transform: 'log1p' if predictions are log-transformed
    
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    if target_transform == 'log1p':
        # Evaluate on log scale
        metrics['mae_log'] = mae(y_true, y_pred)
        metrics['rmse_log'] = rmse(y_true, y_pred)
        
        # Convert to original scale for SMAPE
        y_true_orig = np.expm1(y_true)
        y_pred_orig = np.expm1(y_pred)
        metrics['smape'] = smape(y_true_orig, y_pred_orig)
        metrics['mae'] = mae(y_true_orig, y_pred_orig)
        
        # Calibration
        metrics['mean_pred'] = np.mean(y_pred_orig)
        metrics['mean_true'] = np.mean(y_true_orig)
        metrics['calibration_ratio'] = metrics['mean_pred'] / metrics['mean_true']
    else:
        metrics['smape'] = smape(y_true, y_pred)
        metrics['mae'] = mae(y_true, y_pred)
        metrics['rmse'] = rmse(y_true, y_pred)
        
    return metrics
