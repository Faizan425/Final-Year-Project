import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
import torch
import numpy as np
import random
from src.datasets.water_dataset import DataModule
from src.models.lstm import LSTMModel
from src.models.gru import GRUModel
from src.models.vanilla_transformer import VanillaTransformer
from src.models.itransformer import iTransformer
from src.models.proposed_transformer import ProposedTransformer
from src.training.trainer import Trainer

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    with open('configs/experiment.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    set_seed(config['training']['seed'])
    
    print("Initializing DataModule...")
    dm = DataModule()
    
    num_features = len(config['data']['feature_cols'])
    horizon = config['task']['horizon_hours']
    lookback = config['task']['lookback_hours']
    target_idx = dm.target_idx
    
    # Standard DataLoaders
    train_dl, val_dl, test_dl = dm.get_standard_dataloaders()
    
    # Memory DataLoaders
    mem_train_dl, mem_val_dl, mem_test_dl = dm.get_seasonal_memory_dataloaders()
    
    models_to_train = [
        ("LSTM", LSTMModel(num_features, horizon, **config['models']['lstm']), False, train_dl, val_dl),
        ("GRU", GRUModel(num_features, horizon, **config['models']['gru']), False, train_dl, val_dl),
        ("Vanilla_Transformer", VanillaTransformer(num_features, horizon, **config['models']['vanilla_transformer']), False, train_dl, val_dl),
        ("iTransformer", iTransformer(num_features, lookback, horizon, target_idx=target_idx, **config['models']['itransformer']), False, train_dl, val_dl),
        ("Transformer_Seasonal_Memory", ProposedTransformer(num_features, horizon, use_memory=True, use_evt=False, **config['models']['vanilla_transformer']), False, mem_train_dl, mem_val_dl),
        ("Transformer_EVT", ProposedTransformer(num_features, horizon, use_memory=False, use_evt=True, **config['models']['vanilla_transformer']), True, train_dl, val_dl),
        ("Transformer_Proposed", ProposedTransformer(num_features, horizon, use_memory=True, use_evt=True, **config['models']['vanilla_transformer']), True, mem_train_dl, mem_val_dl)
    ]
    
    for name, model, is_proposed, t_dl, v_dl in models_to_train:
        print(f"\n{'='*40}\nTraining {name}\n{'='*40}")
        trainer = Trainer(model, config, dm.target_scaler, dm.evt_threshold, is_proposed=is_proposed)
        trainer.train(t_dl, v_dl, model_name=name)

if __name__ == "__main__":
    main()
