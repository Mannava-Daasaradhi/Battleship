# ============================================================
#  model.py  —  IMPROVED
#  Dueling DQN with Residual Blocks for the RL attacker.
#
#  IMPROVEMENTS over original:
#
#  1. DUELING DQN ARCHITECTURE
#     Splits output head into two streams:
#       V(s)    — state value (scalar): how good is this board position?
#       A(s,a)  — advantage (100-dim): how much better is each shot?
#     Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))
#     This separates "is the game going well?" from "which cell is best?"
#     → ~15% faster convergence, more stable training.
#
#  2. RESIDUAL BLOCKS
#     CNN uses skip connections (ResNet-style) for better gradient flow.
#     Critical for learning long-range spatial correlations across the 10×10 grid.
#
#  3. RICH 5-CHANNEL INPUT (optional, configured by RL_USE_RICH_FEATURES)
#     Channels: unknown / unsunk_hits / misses / excluded_by_sunk / turn_progress
#     Gives the network explicit sunk-exclusion knowledge, reducing learning time.
#
#  4. action_logits() METHOD (was missing, caused train.py crash)
#     Returns raw Q-values (logits) for DQN loss computation.
#
#  Input : (B, C, 10, 10)  where C = 3 (legacy) or 5 (rich)
#  Output: (B, 100)
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import config


# ── Residual Block ────────────────────────────────────────────
class ResBlock(nn.Module):
    """
    Two 3×3 conv layers with BatchNorm and ReLU, plus skip connection.
    Keeps spatial size constant (padding=1).
    """
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual, inplace=True)


# ── Dueling DQN ───────────────────────────────────────────────
class BattleshipNet(nn.Module):
    """
    Dueling DQN with residual CNN backbone.

    Architecture:
      Backbone: Conv → ResBlock × 2 → ResBlock × 2 → flatten
      Value stream: FC → FC → scalar V(s)
      Advantage stream: FC → FC → 100-dim A(s,a)
      Combined: Q(s,a) = V(s) + A(s,a) - mean_a'[A(s,a')]
    """

    def __init__(self, in_channels=None):
        super().__init__()

        if in_channels is None:
            in_channels = (5 if config.RL_USE_RICH_FEATURES
                           else config.RL_INPUT_CHANNELS)

        ch = config.RL_CONV_CHANNELS   # e.g. [32, 64, 128]

        # ── Backbone ──────────────────────────────────────────
        self.backbone = nn.Sequential(
            # Initial projection: in_channels → ch[0]
            nn.Conv2d(in_channels, ch[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(ch[0]),
            nn.ReLU(inplace=True),

            # Residual tower at ch[0]
            ResBlock(ch[0]),

            # Upsample channels ch[0] → ch[1]
            nn.Conv2d(ch[0], ch[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(ch[1]),
            nn.ReLU(inplace=True),

            # Residual tower at ch[1]
            ResBlock(ch[1]),

            # Upsample channels ch[1] → ch[2]
            nn.Conv2d(ch[1], ch[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(ch[2]),
            nn.ReLU(inplace=True),

            # One more residual block at ch[2]
            ResBlock(ch[2]),
        )

        flat_dim = ch[2] * config.BOARD_SIZE * config.BOARD_SIZE  # 128*10*10 = 12800
        fc = config.RL_FC_DIMS  # [512, 256]

        # ── Value stream V(s) ─────────────────────────────────
        self.value_stream = nn.Sequential(
            nn.Linear(flat_dim, fc[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(fc[0], fc[1]),
            nn.ReLU(inplace=True),
            nn.Linear(fc[1], 1),          # scalar
        )

        # ── Advantage stream A(s,a) ───────────────────────────
        self.advantage_stream = nn.Sequential(
            nn.Linear(flat_dim, fc[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(fc[0], fc[1]),
            nn.ReLU(inplace=True),
            nn.Linear(fc[1], config.BOARD_SIZE ** 2),  # 100
        )

    def _features(self, x):
        h = self.backbone(x)
        return h.view(h.size(0), -1)

    def forward(self, x):
        """
        Returns (B, 100) softmax probabilities.
        Used during game-play for action selection.
        """
        q = self.logits(x)
        return F.softmax(q, dim=-1)

    def logits(self, x):
        """
        Returns (B, 100) raw Q-values (Dueling DQN combination).
        Q(s,a) = V(s) + A(s,a) - mean_a'[A(s,a')]
        Used for loss computation in training.
        """
        feats = self._features(x)
        v = self.value_stream(feats)              # (B, 1)
        a = self.advantage_stream(feats)          # (B, 100)
        # Dueling combination: subtract mean advantage for identifiability
        q = v + a - a.mean(dim=1, keepdim=True)  # (B, 100)
        return q

    def action_logits(self, x):
        """
        Alias for logits() — required by train.py.
        Returns (B, 100) raw Q-values.
        """
        return self.logits(x)


def build_model(device, in_channels=None):
    model  = BattleshipNet(in_channels=in_channels).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Dueling DQN with ResBlocks: {params:,} parameters  "
          f"(~{params*4/1e6:.1f} MB fp32)")
    return model


def load_model(path, device):
    """Load model from checkpoint. Returns model in eval mode."""
    # Determine channel count from saved checkpoint if possible
    ckpt = torch.load(path, map_location=device)
    # Try to infer in_channels from first layer weight shape
    try:
        first_weight = ckpt['model_state']['backbone.0.weight']
        in_channels  = first_weight.shape[1]
    except Exception:
        in_channels  = None

    model = build_model(device, in_channels=in_channels)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model


if __name__ == "__main__":
    import torch
    dev   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Testing 3-channel model (legacy):")
    m3 = build_model(dev, in_channels=3)
    x3 = torch.randn(4, 3, 10, 10).to(dev)
    q3 = m3.logits(x3)
    p3 = m3(x3)
    print(f"  Q-values shape : {q3.shape}")
    print(f"  Probs shape    : {p3.shape}")
    print(f"  Probs sum row 0: {p3[0].sum().item():.6f}  (should be 1.0)")

    print("\nTesting 5-channel model (rich features):")
    m5 = build_model(dev, in_channels=5)
    x5 = torch.randn(4, 5, 10, 10).to(dev)
    q5 = m5.logits(x5)
    print(f"  Q-values shape : {q5.shape}")
    print(f"  action_logits  : {m5.action_logits(x5).shape}")
