import torch
import torch.nn as nn
import torch.optim as optim
import os
import json
import numpy as np
from ..models.evt_head import evt_gpd_loss

class Trainer:
    def __init__(self, model, config, target_scaler, evt_threshold=None, is_proposed=False):
        self.model = model
        self.config = config
        self.target_scaler = target_scaler
        self.evt_threshold = evt_threshold
        self.is_proposed = is_proposed # True if model returns (forecast, xi, sigma)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=config['training']['learning_rate'], 
            weight_decay=float(config['training']['weight_decay'])
        )
        self.criterion = nn.MSELoss()
        
        # Determine lambda_evt if used
        self.lambda_evt = config['models']['evt']['lambda_evt'] if 'evt' in config['models'] else 0.1

    def train(self, train_loader, val_loader, model_name="model"):
        epochs = self.config['training']['epochs']
        patience = self.config['training']['patience']
        
        if self.config['training'].get('quick_mode', False):
            epochs = 2
            
        best_val_loss = float('inf')
        patience_counter = 0
        
        os.makedirs(self.config['output']['model_dir'], exist_ok=True)
        best_model_path = os.path.join(self.config['output']['model_dir'], f"{model_name}.pth")
        
        history = {'train_loss': [], 'val_loss': []}
        
        for epoch in range(epochs):
            self.model.train()
            train_loss_total = 0.0
            
            for batch in train_loader:
                self.optimizer.zero_grad()
                
                loss = self._compute_loss(batch)
                
                loss.backward()
                self.optimizer.step()
                train_loss_total += loss.item()
                
            val_loss_total = 0.0
            self.model.eval()
            with torch.no_grad():
                for batch in val_loader:
                    loss = self._compute_loss(batch)
                    val_loss_total += loss.item()
                    
            train_loss = train_loss_total / len(train_loader)
            val_loss = val_loss_total / len(val_loader)
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), best_model_path)
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break
                
        # Load best model
        self.model.load_state_dict(torch.load(best_model_path, weights_only=True))
        return history

    def _compute_loss(self, batch):
        if len(batch) == 4:
            # SeasonalMemoryDataset: x, memory_x, y, mask
            x, memory_x, y, mask = [b.to(self.device) for b in batch]
            if self.is_proposed:
                outputs = self.model(x, memory_x)
            else:
                outputs = self.model(x) # ignore memory_x if not used
        else:
            # Standard Dataset: x, y, mask
            x, y, mask = [b.to(self.device) for b in batch]
            if self.is_proposed:
                outputs = self.model(x)
            else:
                outputs = self.model(x)
                
        if isinstance(outputs, tuple):
            forecast, xi, sigma = outputs
            mse_loss = self.criterion(forecast, y)
            
            # Compute EVT loss
            # EVT loss needs unscaled targets (since threshold is unscaled)
            # or scaled threshold. We will unscale predictions and targets.
            if self.evt_threshold is not None:
                # To do this safely with gradients, we can use the scaler parameters
                # target_scaler.mean_[0] and target_scaler.scale_[0]
                mu = torch.tensor(self.target_scaler.mean_[0], device=self.device, dtype=torch.float32)
                std = torch.tensor(self.target_scaler.scale_[0], device=self.device, dtype=torch.float32)
                
                unscaled_y = y * std + mu
                
                evt_loss = evt_gpd_loss(unscaled_y, forecast * std + mu, xi, sigma, self.evt_threshold)
                return mse_loss + self.lambda_evt * evt_loss
            else:
                return mse_loss
        else:
            forecast = outputs
            return self.criterion(forecast, y)

    def predict(self, dataloader):
        self.model.eval()
        all_preds = []
        all_trues = []
        
        with torch.no_grad():
            for batch in dataloader:
                if len(batch) == 4:
                    x, memory_x, y, mask = [b.to(self.device) for b in batch]
                    if self.is_proposed:
                        outputs = self.model(x, memory_x)
                    else:
                        outputs = self.model(x)
                else:
                    x, y, mask = [b.to(self.device) for b in batch]
                    outputs = self.model(x)
                    
                if isinstance(outputs, tuple):
                    forecast = outputs[0]
                else:
                    forecast = outputs
                    
                all_preds.append(forecast.cpu().numpy())
                all_trues.append(y.cpu().numpy())
                
        preds = np.concatenate(all_preds, axis=0)
        trues = np.concatenate(all_trues, axis=0)
        
        # Inverse transform
        preds_unscaled = self.target_scaler.inverse_transform(preds)
        trues_unscaled = self.target_scaler.inverse_transform(trues)
        
        return preds_unscaled, trues_unscaled
