"""
Transformer encoder — paper Sec. IV-B:
  - Input projection: 23-dim -> d_model=128 (learned linear layer)
  - Fixed sinusoidal positional encoding
  - 4 stacked encoder blocks: multi-head self-attention (8 heads, d_k=16, d_model=128)
    + position-wise FFN (d_ff=256, GELU), Post-LN residuals, dropout p=0.1
  - Output: context vector c_t = encoder output at the final timestep position (128-dim)
"""
import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class EncoderBlock(nn.Module):
    """Post-LN transformer encoder block (attention -> add&norm -> FFN -> add&norm)."""

    def __init__(self, d_model=128, n_heads=8, d_ff=256, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        attn_out, _ = self.self_attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        x = self.norm1(x + self.dropout1(attn_out))  # Post-LN
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_out))   # Post-LN
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, input_dim=23, d_model=128, n_heads=8, d_ff=256, n_blocks=4,
                 dropout=0.1, max_len=64):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.blocks = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_blocks)]
        )
        self.d_model = d_model

    def forward(self, x):
        """
        x: (batch, T, input_dim) raw feature sequence
        returns: context vector c_t of shape (batch, d_model) — encoder output
                 at the final timestep, per the paper.
        """
        h = self.input_proj(x)
        h = self.pos_enc(h)
        for block in self.blocks:
            h = block(h)
        return h[:, -1, :]  # final-timestep context vector


class ForecastHead(nn.Module):
    """Used only during Phase-1 supervised pretraining: predicts next-step price direction."""

    def __init__(self, d_model=128):
        super().__init__()
        self.head = nn.Linear(d_model, 1)  # binary logit: P(up)

    def forward(self, context_vec):
        return self.head(context_vec).squeeze(-1)


if __name__ == "__main__":
    enc = TransformerEncoder()
    x = torch.randn(4, 30, 23)
    c = enc(x)
    print("context vector shape:", c.shape)  # expect (4, 128)
    n_params = sum(p.numel() for p in enc.parameters())
    print(f"encoder params: {n_params:,}")
