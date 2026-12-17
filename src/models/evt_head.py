import torch
import torch.nn as nn
import torch.nn.functional as F

class EVTHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.fc_xi = nn.Linear(d_model, 1)
        self.fc_sigma = nn.Linear(d_model, 1)
        
    def forward(self, context):
        # context: [batch, d_model]
        # output xi (shape parameter) and sigma (scale parameter)
        
        # xi is typically bounded. Let's bound it between -0.5 and 0.5 using tanh
        raw_xi = self.fc_xi(context)
        xi = 0.5 * torch.tanh(raw_xi)
        
        # sigma must be positive
        raw_sigma = self.fc_sigma(context)
        sigma = F.softplus(raw_sigma) + 1e-6
        
        return xi, sigma

def evt_gpd_loss(y_true, y_pred, xi, sigma, threshold):
    """
    Computes the Conditional GPD negative log-likelihood for tail exceedances.
    y_true: [batch, horizon] (unscaled or scaled, must match threshold)
    y_pred: [batch, horizon]
    xi: [batch, 1]
    sigma: [batch, 1]
    threshold: float
    """
    batch_size, horizon = y_true.shape
    
    # We only care about instances where y_true > threshold
    # Since xi and sigma are per-sequence, we need to adapt them to each exceedance.
    
    # Find exceedances
    mask = y_true > threshold
    
    if not mask.any():
        return torch.tensor(0.0, device=y_true.device, requires_grad=True)
    
    # y_pred should serve as the location parameter (mu) in some formulations,
    # but here the formulation is typically z = y - u for y > u.
    # Wait, the specification says:
    # "z = y - u for y > u. Use the GPD negative log likelihood."
    # The GPD log likelihood is:
    # LL = -log(sigma) - (1 + 1/xi) * log(1 + xi * z / sigma) if xi != 0
    
    z = y_true[mask] - threshold
    
    # Expand xi and sigma to match mask
    xi_expanded = xi.expand(batch_size, horizon)[mask]
    sigma_expanded = sigma.expand(batch_size, horizon)[mask]
    
    # Ensure numerical stability
    # if 1 + xi * z / sigma <= 0, LL is undefined (infinity)
    arg = 1.0 + xi_expanded * z / sigma_expanded
    
    # Clamp to avoid log(<=0)
    arg = torch.clamp(arg, min=1e-6)
    
    # Approximation for xi ~ 0
    # LL = -log(sigma) - z / sigma
    
    # Use where to handle near-zero xi
    is_zero = torch.abs(xi_expanded) < 1e-4
    
    ll_zero = -torch.log(sigma_expanded) - (z / sigma_expanded)
    ll_non_zero = -torch.log(sigma_expanded) - (1.0 + 1.0 / xi_expanded) * torch.log(arg)
    
    ll = torch.where(is_zero, ll_zero, ll_non_zero)
    
    # We want to MINIMIZE negative log likelihood
    nll = -ll.mean()
    
    return nll
