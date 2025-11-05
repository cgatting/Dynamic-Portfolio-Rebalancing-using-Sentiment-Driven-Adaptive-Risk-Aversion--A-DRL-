"""
Risk Aversion Network (RAN)
Outputs dynamic lambda_t in [lambda_min, lambda_max] given risk features.

Inputs: [VIX (normalized), BTC_sentiment, TSLA_sentiment, current_drawdown]
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


class RiskAversionNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int = 4,
        hidden_layers: List[int] = [64, 32],
        dropout: float = 0.0,
        lambda_min: float = 0.0,
        lambda_max: float = 2.0,
    ):
        super().__init__()
        layers = []
        last = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
            last = h
        self.mlp = nn.Sequential(*layers) if layers else nn.Identity()
        self.out = nn.Linear(last, 1) if layers else nn.Linear(input_dim, 1)
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mlp(x)
        raw = self.out(h)
        # Sigmoid to [0,1], then scale to [lambda_min, lambda_max]
        s = torch.sigmoid(raw)
        lam = self.lambda_min + s * (self.lambda_max - self.lambda_min)
        return lam.squeeze(-1)


def build_ran_from_config(cfg: dict) -> RiskAversionNetwork:
    ran_cfg = cfg.get("ran", {})
    return RiskAversionNetwork(
        input_dim=4,
        hidden_layers=ran_cfg.get("hidden_layers", [64, 32]),
        dropout=ran_cfg.get("dropout", 0.0),
        lambda_min=ran_cfg.get("lambda_min", 0.0),
        lambda_max=ran_cfg.get("lambda_max", 2.0),
    )