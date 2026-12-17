import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Dict, Optional
import yaml
from datetime import timedelta

class WaterDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, timestamps_target: List[pd.Timestamp]):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.timestamps_target = timestamps_target

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class SeasonalMemoryDataset(Dataset):
    """
    Dataset that provides the standard sequence plus indices or actual sequences
    for the retrieved memory windows (seasonal, peak).
    """
    def __init__(self, X: np.ndarray, y: np.ndarray, 
                 memory_x: np.ndarray, 
                 timestamps_target: List[pd.Timestamp]):
        self.X = torch.FloatTensor(X) # [batch, recent_window, features]
        self.y = torch.FloatTensor(y) # [batch, horizon]
        self.memory_x = torch.FloatTensor(memory_x) # [batch, memory_tokens, features]
        self.timestamps_target = timestamps_target

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.memory_x[idx], self.y[idx]

class DataModule:
    def __init__(self, config_path: str = 'configs/experiment.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.df = pd.read_csv(self.config['data']['processed_data_path'])
        self.df['timestamp_utc'] = pd.to_datetime(self.df['timestamp_utc'])
        self.df['timestamp_local'] = pd.to_datetime(self.df['timestamp_local'], utc=True).dt.tz_convert('Europe/Rome')
        
        self.lookback = self.config['task']['lookback_hours']
        self.horizon = self.config['task']['horizon_hours']
        self.target_col = self.config['data']['target_col']
        self.feature_cols = self.config['data']['feature_cols']
        
        # Scaling
        self.scaler = StandardScaler()
        self.target_scaler = StandardScaler() # Useful for inverse transform of predictions
        
        self.target_idx = self.feature_cols.index(self.target_col)
        
        self._prepare_data()

    def _prepare_data(self):
        # 1. Chronological Split via dates
        train_start = pd.to_datetime(self.config['data']['train_start'], utc=True)
        train_end = pd.to_datetime(self.config['data']['train_end'], utc=True)
        val_start = pd.to_datetime(self.config['data']['val_start'], utc=True)
        val_end = pd.to_datetime(self.config['data']['val_end'], utc=True)
        test_start = pd.to_datetime(self.config['data']['test_start'], utc=True)
        test_end = pd.to_datetime(self.config['data']['test_end'], utc=True)
        
        train_mask = (self.df['timestamp_utc'] >= train_start) & (self.df['timestamp_utc'] <= train_end)
        train_df = self.df[train_mask]
        
        # Fit scaler on training data features
        self.scaler.fit(train_df[self.feature_cols].values)
        self.target_scaler.fit(train_df[[self.target_col]].values)
        
        evt_pct = self.config['models']['evt']['threshold_percentile']
        self.evt_threshold = np.quantile(train_df[self.target_col].values, evt_pct)
        
        scaled_features = self.scaler.transform(self.df[self.feature_cols].values)
        self.unscaled_targets = self.df[self.target_col].values
        self.timestamps_utc = self.df['timestamp_utc']
        self.timestamps_local = self.df['timestamp_local']
        
        # We need to know if target was missing to exclude it from metrics
        self.target_missing = self.df['demand_was_missing'].values
        
        self.X_all, self.y_all, self.ts_all, self.mask_all = self._create_sequences(
            scaled_features, 
            self.unscaled_targets, 
            self.timestamps_utc.tolist(), 
            self.target_missing
        )
        
        self.train_idx, self.val_idx, self.test_idx = [], [], []
        
        for i in range(len(self.X_all)):
            target_start_ts = self.ts_all[i]
            target_end_ts = self.timestamps_utc.iloc[i + self.lookback + self.horizon - 1]
            
            # Map by dates
            if target_start_ts >= train_start and target_end_ts <= train_end:
                self.train_idx.append(i)
            elif target_start_ts >= val_start and target_end_ts <= val_end:
                self.val_idx.append(i)
            elif target_start_ts >= test_start and target_end_ts <= test_end:
                self.test_idx.append(i)

    def _create_sequences(self, features: np.ndarray, targets: np.ndarray, timestamps, missing_flags) -> Tuple[np.ndarray, np.ndarray, List, np.ndarray]:
        X, y, ts, mask = [], [], [], []
        total_len = len(features)
        
        for i in range(total_len - self.lookback - self.horizon + 1):
            X.append(features[i: i + self.lookback])
            scaled_y = self.target_scaler.transform(targets[i + self.lookback: i + self.lookback + self.horizon].reshape(-1, 1)).flatten()
            y.append(scaled_y)
            ts.append(timestamps[i + self.lookback])
            # mask is 1 if valid, 0 if it was missing (imputed)
            # if ANY target was missing in the horizon, we might mask the whole sequence
            horizon_flags = missing_flags[i + self.lookback: i + self.lookback + self.horizon]
            mask.append(1 if sum(horizon_flags) == 0 else 0)
            
        return np.array(X), np.array(y), ts, np.array(mask)

    def get_standard_dataloaders(self, batch_size=None):
        bs = batch_size or self.config['training']['batch_size']
        
        train_ds = TensorDataset(torch.FloatTensor(self.X_all[self.train_idx]), 
                                 torch.FloatTensor(self.y_all[self.train_idx]),
                                 torch.FloatTensor(self.mask_all[self.train_idx]))
        val_ds = TensorDataset(torch.FloatTensor(self.X_all[self.val_idx]), 
                               torch.FloatTensor(self.y_all[self.val_idx]),
                               torch.FloatTensor(self.mask_all[self.val_idx]))
        test_ds = TensorDataset(torch.FloatTensor(self.X_all[self.test_idx]), 
                                torch.FloatTensor(self.y_all[self.test_idx]),
                                torch.FloatTensor(self.mask_all[self.test_idx]))
        
        train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=bs, shuffle=False)
        test_dl = DataLoader(test_ds, batch_size=bs, shuffle=False)
        
        return train_dl, val_dl, test_dl

    def generate_seasonal_memory_sequences(self):
        """
        Retrieves historical windows for the custom model.
        """
        mem_cfg = self.config['models']['seasonal_memory']
        s_window = mem_cfg['seasonal_window']
        p_window = mem_cfg['peak_window']
        num_peaks = mem_cfg['num_peak_windows']
        
        memory_x_all = []
        
        # scaled_features is what we use to build memory
        scaled_features = self.scaler.transform(self.df[self.feature_cols].values)
        unscaled_target = self.df[self.target_col].values
        
        for i in range(len(self.X_all)):
            origin_idx = i + self.lookback # forecast origin
            origin_time_local = self.timestamps_local.iloc[origin_idx]
            
            # CAUSALITY RULE: All retrieved memory MUST be strictly < origin_idx
            # 1. Seasonal Memory
            # Look for same hour and day approximately 1 year ago (364 days to match day of week, or 365)
            # We want a window of `s_window` hours.
            target_seasonal_end = origin_time_local - pd.Timedelta(days=364)
            # Find the closest index strictly before origin_idx that matches this time
            # Fallback to nearest if not exact.
            
            # To keep it efficient, we approximate index by 364 * 24 hours.
            approx_seasonal_idx = origin_idx - (364 * 24)
            
            seasonal_segment = np.zeros((s_window, len(self.feature_cols)))
            if approx_seasonal_idx >= s_window:
                seasonal_segment = scaled_features[approx_seasonal_idx - s_window : approx_seasonal_idx]
            else:
                # If we don't have a year of history, fallback to previous week (7 days)
                approx_week_idx = origin_idx - (7 * 24)
                if approx_week_idx >= s_window:
                    seasonal_segment = scaled_features[approx_week_idx - s_window : approx_week_idx]
                    
            # 2. Historical Peak Memory
            # To be highly efficient, precompute the rolling sum outside the loop
            if not hasattr(self, '_full_rolling_sum'):
                self._full_rolling_sum = np.convolve(unscaled_target, np.ones(p_window, dtype=int), 'valid')
                
            peaks = []
            if origin_idx > p_window:
                # We only consider peaks strictly before origin
                valid_length = origin_idx - p_window + 1
                if valid_length > 0:
                    current_rolling = self._full_rolling_sum[:valid_length]
                    # argpartition is much faster than argsort for top K
                    # but we need to handle overlaps, so we might need more than K.
                    # Just argsort is fast enough if we don't recreate the array.
                    sorted_indices = np.argsort(current_rolling)[::-1]
                    
                    for peak_idx in sorted_indices:
                        overlap = False
                        for existing_peak in peaks:
                            if abs(peak_idx - existing_peak) < p_window:
                                overlap = True
                                break
                        if not overlap:
                            peaks.append(peak_idx)
                        if len(peaks) == num_peaks:
                            break
            
            # Extract peak segments
            peak_segments = []
            for peak_start in peaks:
                peak_segments.append(scaled_features[peak_start : peak_start + p_window])
                
            # If not enough peaks found (e.g., at the very beginning of dataset), pad with zeros
            while len(peak_segments) < num_peaks:
                peak_segments.append(np.zeros((p_window, len(self.feature_cols))))
                
            # Concatenate seasonal and peaks
            memory_concat = np.concatenate([seasonal_segment] + peak_segments, axis=0)
            memory_x_all.append(memory_concat)
            
        self.memory_x_all = np.array(memory_x_all)

    def get_seasonal_memory_dataloaders(self, batch_size=None):
        if not hasattr(self, 'memory_x_all'):
            self.generate_seasonal_memory_sequences()
            
        bs = batch_size or self.config['training']['batch_size']
        
        train_ds = TensorDataset(torch.FloatTensor(self.X_all[self.train_idx]), 
                                 torch.FloatTensor(self.memory_x_all[self.train_idx]),
                                 torch.FloatTensor(self.y_all[self.train_idx]),
                                 torch.FloatTensor(self.mask_all[self.train_idx]))
        val_ds = TensorDataset(torch.FloatTensor(self.X_all[self.val_idx]), 
                               torch.FloatTensor(self.memory_x_all[self.val_idx]),
                               torch.FloatTensor(self.y_all[self.val_idx]),
                               torch.FloatTensor(self.mask_all[self.val_idx]))
        test_ds = TensorDataset(torch.FloatTensor(self.X_all[self.test_idx]), 
                                torch.FloatTensor(self.memory_x_all[self.test_idx]),
                                torch.FloatTensor(self.y_all[self.test_idx]),
                                torch.FloatTensor(self.mask_all[self.test_idx]))
        
        return (
            DataLoader(train_ds, batch_size=bs, shuffle=True),
            DataLoader(val_ds, batch_size=bs, shuffle=False),
            DataLoader(test_ds, batch_size=bs, shuffle=False)
        )
