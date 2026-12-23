"""Small decoder-style transformer, following the setup of Nanda et al. (ICLR 2023):
1 layer, d_model=128, 4 heads, d_mlp=512, ReLU MLP, no LayerNorm by default.
The prediction is read from the final ("=") position.
"""
import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_mlp, layernorm):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, bias=True, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_mlp), nn.ReLU(), nn.Linear(d_mlp, d_model))
        self.ln1 = nn.LayerNorm(d_model) if layernorm else nn.Identity()
        self.ln2 = nn.LayerNorm(d_model) if layernorm else nn.Identity()

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        x = x + self.mlp(self.ln2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, p, d_model=128, n_heads=4, d_mlp=512, n_layers=1, seq_len=3, layernorm=False, init_scale=1.0):
        super().__init__()
        self.p = p
        self.embed = nn.Embedding(p + 1, d_model)  # p number tokens + "="
        # Nanda et al. initialize embeddings with std 1/sqrt(d_model). PyTorch's default is std 1,
        # i.e. init_scale = sqrt(d_model) (~11.3 for d_model=128); large init norms are known to
        # delay grokking (Liu et al., "Omnigrok", ICLR 2023).
        nn.init.normal_(self.embed.weight, std=init_scale / d_model ** 0.5)
        self.pos = nn.Parameter(torch.randn(seq_len, d_model) / d_model ** 0.5)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_mlp, layernorm) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model) if layernorm else nn.Identity()
        self.unembed = nn.Linear(d_model, p, bias=False)
        mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask)

    def forward(self, x):
        h = self.embed(x) + self.pos[: x.shape[1]]
        for blk in self.blocks:
            h = blk(h, self.mask)
        return self.unembed(self.ln_f(h[:, -1]))
