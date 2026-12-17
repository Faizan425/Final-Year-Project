import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return x

class VanillaTransformer(nn.Module):
    def __init__(self, num_features: int, horizon: int, d_model: int = 64, 
                 n_heads: int = 4, num_encoder_layers: int = 2, 
                 feedforward_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.feature_embedding = nn.Linear(num_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=feedforward_dim, 
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_encoder_layers)
        
        # We'll use the representation of the last token to forecast
        self.forecast_head = nn.Linear(d_model, horizon)

    def forward(self, x):
        # x shape: [batch, lookback, num_features]
        emb = self.feature_embedding(x) # [batch, lookback, d_model]
        emb = self.pos_encoder(emb)
        
        encoded = self.transformer_encoder(emb) # [batch, lookback, d_model]
        
        last_context = encoded[:, -1, :] # [batch, d_model]
        forecast = self.forecast_head(last_context) # [batch, horizon]
        
        return forecast
