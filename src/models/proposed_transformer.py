import torch
import torch.nn as nn
from .vanilla_transformer import PositionalEncoding
from .evt_head import EVTHead

class ProposedTransformer(nn.Module):
    def __init__(self, num_features: int, horizon: int, d_model: int = 64, 
                 n_heads: int = 4, num_encoder_layers: int = 2, 
                 feedforward_dim: int = 128, dropout: float = 0.1,
                 use_memory: bool = True, use_evt: bool = True):
        super().__init__()
        self.use_memory = use_memory
        self.use_evt = use_evt
        
        self.feature_embedding = nn.Linear(num_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Segment embeddings to distinguish recent vs memory tokens
        if self.use_memory:
            self.segment_embedding = nn.Embedding(2, d_model)
            
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=feedforward_dim, 
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_encoder_layers)
        
        self.forecast_head = nn.Linear(d_model, horizon)
        
        if self.use_evt:
            self.evt_head = EVTHead(d_model)

    def forward(self, recent_x, memory_x=None):
        # recent_x: [batch, lookback, num_features]
        # memory_x: [batch, memory_len, num_features] or None
        
        emb_recent = self.feature_embedding(recent_x)
        if self.use_memory and memory_x is not None:
            emb_memory = self.feature_embedding(memory_x)
            
            # Segment IDs: 0 for recent, 1 for memory
            seg_recent = torch.zeros(recent_x.size(1), dtype=torch.long, device=recent_x.device)
            seg_memory = torch.ones(memory_x.size(1), dtype=torch.long, device=memory_x.device)
            
            emb_recent = emb_recent + self.segment_embedding(seg_recent)
            emb_memory = emb_memory + self.segment_embedding(seg_memory)
            
            # Concat along sequence dimension
            emb = torch.cat([emb_recent, emb_memory], dim=1)
        else:
            emb = emb_recent
            
        emb = self.pos_encoder(emb)
        
        encoded = self.transformer_encoder(emb)
        
        # We'll use the representation of the last token of the *recent* sequence
        # If we concatenated, recent is at the beginning [0:lookback]
        # So the last recent token is at index (lookback - 1)
        lookback = recent_x.size(1)
        last_context = encoded[:, lookback - 1, :]
        
        forecast = self.forecast_head(last_context)
        
        if self.use_evt:
            xi, sigma = self.evt_head(last_context)
            return forecast, xi, sigma
            
        return forecast
