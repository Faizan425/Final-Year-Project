import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
import torch
import numpy as np
import pandas as pd
import random

from src.datasets.water_dataset import DataModule
from src.models.lstm import LSTMModel
from src.models.gru import GRUModel
from src.models.vanilla_transformer import VanillaTransformer
from src.models.itransformer import iTransformer
from src.models.proposed_transformer import ProposedTransformer
from src.training.trainer import Trainer
from src.evaluation.metrics import calculate_metrics

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def main():
    # Only run the final seed (42 and 123 are already saved)
    seeds = [456]
    
    with open('configs/experiment.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    print("Initializing DataModule...")
    dm = DataModule()
    
    num_features = len(config['data']['feature_cols'])
    horizon = config['task']['horizon_hours']
    lookback = config['task']['lookback_hours']
    target_idx = dm.target_idx
    
    train_dl, val_dl, test_dl = dm.get_standard_dataloaders()
    mem_train_dl, mem_val_dl, mem_test_dl = dm.get_seasonal_memory_dataloaders()
    
    evt_threshold = dm.evt_threshold
    
    # Extract actuals and masks for test evaluation
    test_indices = dm.test_idx
    test_actuals = []
    test_masks = []
    for idx in test_indices:
        test_actuals.append(dm.unscaled_targets[idx + lookback: idx + lookback + horizon])
        horizon_missing = dm.target_missing[idx + lookback: idx + lookback + horizon]
        test_masks.append(1 - horizon_missing)
    
    test_actuals = np.array(test_actuals)
    test_masks = np.array(test_masks)
    
    for seed in seeds:
        print(f"\n========================================")
        print(f"RUNNING SEED {seed}")
        print(f"========================================")
        
        set_seed(seed)
        
        seed_dir = f"results/seeds/seed_{seed}"
        os.makedirs(f"{seed_dir}/models", exist_ok=True)
        os.makedirs(f"{seed_dir}/metrics", exist_ok=True)
        os.makedirs(f"{seed_dir}/predictions", exist_ok=True)
        
        # We must re-instantiate the models for each seed so they get random initialized weights
        models_to_train = [
            ("LSTM", LSTMModel(num_features, horizon, **config['models']['lstm']), False, train_dl, val_dl, test_dl),
            ("GRU", GRUModel(num_features, horizon, **config['models']['gru']), False, train_dl, val_dl, test_dl),
            ("Vanilla_Transformer", VanillaTransformer(num_features, horizon, **config['models']['vanilla_transformer']), False, train_dl, val_dl, test_dl),
            ("iTransformer", iTransformer(num_features, lookback, horizon, target_idx=target_idx, **config['models']['itransformer']), False, train_dl, val_dl, test_dl),
            ("Transformer_Seasonal_Memory", ProposedTransformer(num_features, horizon, use_memory=True, use_evt=False, **config['models']['vanilla_transformer']), False, mem_train_dl, mem_val_dl, mem_test_dl),
            ("Transformer_EVT", ProposedTransformer(num_features, horizon, use_memory=False, use_evt=True, **config['models']['vanilla_transformer']), True, train_dl, val_dl, test_dl),
            ("Transformer_Proposed", ProposedTransformer(num_features, horizon, use_memory=True, use_evt=True, **config['models']['vanilla_transformer']), True, mem_train_dl, mem_val_dl, mem_test_dl)
        ]
        
        # Override output config to write inside the seed directory
        seed_config = yaml.safe_load(yaml.dump(config))
        seed_config['output']['model_dir'] = f"{seed_dir}/models"
        
        all_metrics = []
        predictions_dict = {'Actual': test_actuals}
        
        for name, model, is_proposed, t_dl, v_dl, test_dl_current in models_to_train:
            print(f"--- Training & Evaluating {name} ---")
            
            trainer = Trainer(model, seed_config, dm.target_scaler, dm.evt_threshold, is_proposed=is_proposed)
            history = trainer.train(t_dl, v_dl, model_name=name)
            
            # Save history
            pd.DataFrame(history).to_csv(f"{seed_dir}/metrics/{name}_history.csv", index=False)
            
            # Predict and evaluate
            preds, trues = trainer.predict(test_dl_current)
            
            metrics = calculate_metrics(trues, preds, mask=test_masks, threshold=evt_threshold)
            metrics['Model'] = name
            metrics['Seed'] = seed
            all_metrics.append(metrics)
            
            predictions_dict[name] = preds
            
        metrics_df = pd.DataFrame(all_metrics)
        metrics_df.to_csv(f"{seed_dir}/metrics/model_comparison.csv", index=False)
        np.savez(f"{seed_dir}/predictions/predictions_all_models.npz", **predictions_dict)
        
        print(f"Seed {seed} finished. Saved to {seed_dir}")

if __name__ == "__main__":
    main()
