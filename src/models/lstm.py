import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, num_features: int, horizon: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.head = nn.Linear(hidden_size, horizon)
        
    def forward(self, x):
        # x shape: [batch, lookback, features]
        lstm_out, _ = self.lstm(x)
        # Take the output of the last time step
        last_out = lstm_out[:, -1, :] # [batch, hidden_size]
        forecast = self.head(last_out) # [batch, horizon]
        return forecast
