"""
=============================================================================
 dueling_dqn_resnet.py — Advanced Neural Architecture
=============================================================================
Dueling DQN with Residual Blocks. 
Splits output into Value V(s) and Advantage A(s,a) streams for faster convergence.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import settings

BOARD_SQUARES = settings.BOARD_SIZE ** 2

class ResBlock(nn.Module):
    """Standard ResNet Block with skip connections to preserve spatial gradients."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual, inplace=True)

class DuelingDQN(nn.Module):
    """
    Enterprise Dueling DQN.
    Backbone: Convolutional layers + Residual Blocks.
    Heads: State-Value Stream & Action-Advantage Stream.
    """
    def __init__(self, in_channels: Optional[int] = None):
        super().__init__()
        in_channels = in_channels or (5 if settings.RL_USE_RICH_FEATURES else settings.RL_INPUT_CHANNELS)
        ch = settings.RL_CONV_CHANNELS

        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, ch[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(ch[0]),
            nn.ReLU(inplace=True),
            ResBlock(ch[0]),
            
            nn.Conv2d(ch[0], ch[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(ch[1]),
            nn.ReLU(inplace=True),
            ResBlock(ch[1]),
            
            nn.Conv2d(ch[1], ch[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(ch[2]),
            nn.ReLU(inplace=True),
            ResBlock(ch[2]),
        )

        flat_dim = ch[2] * BOARD_SQUARES
        fc = settings.RL_FC_DIMS

        self.value_stream = nn.Sequential(
            nn.Linear(flat_dim, fc[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(fc[0], fc[1]),
            nn.ReLU(inplace=True),
            nn.Linear(fc[1], 1),
        )

        self.advantage_stream = nn.Sequential(
            nn.Linear(flat_dim, fc[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(fc[0], fc[1]),
            nn.ReLU(inplace=True),
            nn.Linear(fc[1], BOARD_SQUARES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns softmax probabilities for game-play action selection."""
        return F.softmax(self.logits(x), dim=-1)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw Q-values: Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))"""
        h = self.backbone(x)
        feats = h.view(h.size(0), -1)
        
        v = self.value_stream(feats)
        a = self.advantage_stream(feats)
        
        return v + a - a.mean(dim=1, keepdim=True)

def build_model(device: torch.device, in_channels: Optional[int] = None) -> DuelingDQN:
    """Instantiates the model and moves it to the target device."""
    model = DuelingDQN(in_channels=in_channels).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Dueling DQN Initialized: {params:,} parameters (~{params*4/1e6:.1f} MB)")
    return model