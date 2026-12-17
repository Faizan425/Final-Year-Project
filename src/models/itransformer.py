import torch
import torch.nn as nn

class iTransformer(nn.Module):
    def __init__(self, num_features: int, lookback: int, horizon: int, d_model: int = 64, 
                 n_heads: int = 4, num_encoder_layers: int = 2, 
                 feedforward_dim: int = 128, dropout: float = 0.1, target_idx: int = 0):
        super().__init__()
        self.target_idx = target_idx
        
        # Project each variable's time series (length=lookback) into d_model
        self.projector = nn.Linear(lookback, d_model)
        
        # Learnable variable embeddings (to distinguish variables)
        self.var_embeddings = nn.Parameter(torch.empty(1, num_features, d_model))
        nn.init.normal_(self.var_embeddings, std=0.02)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=feedforward_dim, 
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_encoder_layers)
        
        # Head applied to the target variable's token
        self.forecast_head = nn.Linear(d_model, horizon)

    def forward(self, x):
        # x shape: [batch, lookback, num_features]
        # Transpose to [batch, num_features, lookback]
        x_t = x.transpose(1, 2)
        
        # Project variables into tokens: [batch, num_features, d_model]
        tokens = self.projector(x_t)
        
        # Add variable embeddings
        tokens = tokens + self.var_embeddings
        
        # Cross-variable attention
        encoded = self.transformer_encoder(tokens) # [batch, num_features, d_model]
        
        # Extract target variable representation
        target_repr = encoded[:, self.target_idx, :] # [batch, d_model]
        
        # Forecast
        forecast = self.forecast_head(target_repr) # [batch, horizon]
        
        return forecast
