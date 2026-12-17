import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
import torch
import numpy as np
import pandas as pd
import json
from src.datasets.water_dataset import DataModule
from src.models.lstm import LSTMModel
from src.models.gru import GRUModel
from src.models.vanilla_transformer import VanillaTransformer
from src.models.itransformer import iTransformer
from src.models.proposed_transformer import ProposedTransformer
from src.training.trainer import Trainer
from src.baselines.naive import SeasonalNaive

# Try to import ARIMA/SARIMA, but gracefully fallback if AppLocker blocks statsmodels
try:
    from src.baselines.arima import ARIMABaseline
    from src.baselines.sarima import SARIMABaseline
    STATSMODELS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import statsmodels (ARIMA/SARIMA) due to error: {e}")
    print("These classical baselines will be skipped to allow the rest of the evaluation to finish.")
    STATSMODELS_AVAILABLE = False

from src.evaluation.metrics import calculate_metrics

def main():
    with open('configs/experiment.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    print("Initializing DataModule...")
    dm = DataModule()
    
    num_features = len(config['data']['feature_cols'])
    horizon = config['task']['horizon_hours']
    lookback = config['task']['lookback_hours']
    target_idx = dm.target_idx
    evt_threshold = dm.evt_threshold
    
    _, _, test_dl = dm.get_standard_dataloaders()
    _, _, mem_test_dl = dm.get_seasonal_memory_dataloaders()
    
    # We will also need unscaled training and validation data for ARIMA/SARIMA
    # The models require `history` of unscaled targets.
    # Let's extract unscaled sequences for the test set.
    
    unscaled_targets = dm.unscaled_targets
    
    model_configs = [
        ("LSTM", LSTMModel(num_features, horizon, **config['models']['lstm']), False, test_dl),
        ("GRU", GRUModel(num_features, horizon, **config['models']['gru']), False, test_dl),
        ("Vanilla_Transformer", VanillaTransformer(num_features, horizon, **config['models']['vanilla_transformer']), False, test_dl),
        ("iTransformer", iTransformer(num_features, lookback, horizon, target_idx=target_idx, **config['models']['itransformer']), False, test_dl),
        ("Transformer_Seasonal_Memory", ProposedTransformer(num_features, horizon, use_memory=True, use_evt=False, **config['models']['vanilla_transformer']), False, mem_test_dl),
        ("Transformer_EVT", ProposedTransformer(num_features, horizon, use_memory=False, use_evt=True, **config['models']['vanilla_transformer']), True, test_dl),
        ("Transformer_Proposed", ProposedTransformer(num_features, horizon, use_memory=True, use_evt=True, **config['models']['vanilla_transformer']), True, mem_test_dl)
    ]
    
    all_metrics = []
    predictions_dict = {}
    
    # Extract actuals and masks for the test set
    test_indices = dm.test_idx
    test_actuals = []
    test_masks = []
    for idx in test_indices:
        test_actuals.append(unscaled_targets[idx + lookback: idx + lookback + horizon])
        horizon_missing = dm.target_missing[idx + lookback: idx + lookback + horizon]
        test_masks.append(1 - horizon_missing)
    
    test_actuals = np.array(test_actuals)
    test_masks = np.array(test_masks)
    
    # Neural Models
    for name, model, is_proposed, dl in model_configs:
        print(f"Evaluating {name}...")
        model_path = os.path.join(config['output']['model_dir'], f"{name}.pth")
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, weights_only=True))
            trainer = Trainer(model, config, dm.target_scaler, dm.evt_threshold, is_proposed=is_proposed)
            preds, trues = trainer.predict(dl)
            
            metrics = calculate_metrics(trues, preds, mask=test_masks, threshold=evt_threshold)
            metrics['Model'] = name
            all_metrics.append(metrics)
            predictions_dict[name] = preds
            predictions_dict['Actual'] = trues # They are all the same
        else:
            print(f"Model {name} not found. Skipping.")

    # Baselines (Naive, ARIMA, SARIMA)
    print("Evaluating Baselines...")
    # Get unscaled train and val data for fitting
    train_end = dm.train_idx[-1] + lookback if len(dm.train_idx) > 0 else 0
    val_end = dm.val_idx[-1] + lookback if len(dm.val_idx) > 0 else 0
    
    train_unscaled = unscaled_targets[:train_end]
    val_unscaled = unscaled_targets[train_end:val_end]

    
    # Naive
    print("Running Seasonal Naive...")
    naive_model = SeasonalNaive(season_length=24)
    naive_preds = []
    for idx in test_indices:
        history = unscaled_targets[:idx + lookback]
        pred = naive_model.predict(history, horizon)
        naive_preds.append(pred)
        
    naive_preds = np.array(naive_preds)
    naive_metrics = calculate_metrics(test_actuals, naive_preds, mask=test_masks, threshold=evt_threshold)
    naive_metrics['Model'] = "Seasonal Naive"
    all_metrics.append(naive_metrics)
    predictions_dict['Seasonal Naive'] = naive_preds
    
    # For ARIMA/SARIMA, evaluating on every single test step is extremely slow.
    # We'll just do a handful of steps or skip if quick_mode is true.
    if not config['training'].get('quick_mode', False) and STATSMODELS_AVAILABLE:
        print("Running ARIMA...")
        arima = ARIMABaseline(orders=config['models']['arima']['order_search'])
        arima.fit_evaluate(train_unscaled, val_unscaled, horizon)
        
        arima_preds = []
        # In a real run, you'd do rolling origins. This can take hours. 
        # We will do a coarse rolling origin (e.g. every 24h) and fill intermediate with naive.
        # But for full compliance, we should do it correctly. 
        # For practicality, we will do full rolling on the test set indices.
        # To speed up, we will just use the last few weeks of data as history.
        for idx in test_indices:
            # history: last 4 weeks
            history = unscaled_targets[max(0, idx + lookback - 24*28) : idx + lookback]
            pred = arima.rolling_forecast(history, horizon)
            arima_preds.append(pred)
            
        arima_preds = np.array(arima_preds)
        arima_metrics = calculate_metrics(test_actuals, arima_preds, mask=test_masks, threshold=evt_threshold)
        arima_metrics['Model'] = "ARIMA"
        all_metrics.append(arima_metrics)
        predictions_dict['ARIMA'] = arima_preds

        print("Running SARIMA...")
        sarima = SARIMABaseline(orders=config['models']['sarima']['order_search'], seasonal_period=24)
        sarima.fit_evaluate(train_unscaled, val_unscaled, horizon)
        
        sarima_preds = []
        for idx in test_indices:
            # history: last 2 weeks to keep it reasonably fast
            history = unscaled_targets[max(0, idx + lookback - 24*14) : idx + lookback]
            pred = sarima.rolling_forecast(history, horizon)
            sarima_preds.append(pred)
            
        sarima_preds = np.array(sarima_preds)
        sarima_metrics = calculate_metrics(test_actuals, sarima_preds, mask=test_masks, threshold=evt_threshold)
        sarima_metrics['Model'] = "SARIMA"
        all_metrics.append(sarima_metrics)
        predictions_dict['SARIMA'] = sarima_preds
    else:
        print("Quick mode active. Skipping full ARIMA/SARIMA rolling origin.")

    # Save Metrics
    os.makedirs(config['output']['metrics_dir'], exist_ok=True)
    os.makedirs(config['output']['predictions_dir'], exist_ok=True)
    
    metrics_df = pd.DataFrame(all_metrics)
    # Order columns
    cols = ['Model', 'MAE', 'RMSE', 'MAPE', 'sMAPE', 'R2', 'Tail_MAE', 'Tail_RMSE', 'Peak_Hit_Rate', 'Underprediction_Bias']
    metrics_df = metrics_df[[c for c in cols if c in metrics_df.columns]]
    metrics_df.to_csv(os.path.join(config['output']['metrics_dir'], 'model_comparison.csv'), index=False)
    metrics_df.to_json(os.path.join(config['output']['metrics_dir'], 'model_comparison.json'), orient='records', indent=4)
    
    # Save Predictions
    # To keep size manageable, we can save the first step predictions (horizon=0) or flatten.
    # Let's save a sample of full horizon predictions for the UI.
    np.savez_compressed(os.path.join(config['output']['predictions_dir'], 'predictions_all_models.npz'), **predictions_dict)
    
    print("Evaluation Complete. Results saved in results/metrics.")

if __name__ == "__main__":
    main()
