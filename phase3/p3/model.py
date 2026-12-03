"""nanoTabPFN (Pfefferle et al. 2025) with three changes for 7-class, high-dimensional tasks.

Kept: one token per table cell, alternating attention between features (within a row) and between rows (within a
column, queries attend only to labelled rows), a target column, an MLP decoder on the target-column tokens.
Changed: (1) labels enter through a class embedding with an extra "unlabelled" index instead of a linear map of the
scalar class code, (2) pre-LN blocks with fused SDPA attention, (3) per-column standardization is optional, since the
PCA inputs already carry a meaningful relative scale, and (4) optionally an embedding of each column's log scale is
added to its cells, so standardized inputs keep the relative variance of the principal components.
"""
import torch
import torch.nn.functional as F
from torch import nn

# cuDNN attention builds a new graph for every input shape (~0.25 s each); task shapes vary every step.
torch.backends.cuda.enable_cudnn_sdp(False)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-2]
        split = lambda t: t.flatten(0, -3).unflatten(-1, (self.heads, -1)).transpose(1, 2)  # (N, heads, L, d)  # noqa: E731
        q, (k, v) = split(self.q(x)), self.kv(ctx).chunk(2, -1)
        o = F.scaled_dot_product_attention(q, split(k), split(v))
        return self.out(o.transpose(1, 2).flatten(-2).unflatten(0, lead))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        self.feat_attn = Attention(dim, heads)
        self.row_attn = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, h: torch.Tensor, n_train: int) -> torch.Tensor:  # h: (B, rows, cols, dim)
        a = self.norms[0](h)
        h = h + self.feat_attn(a, a)
        a = self.norms[1](h).transpose(1, 2)  # (B, cols, rows, dim)
        h = h + self.row_attn(a, a[:, :, :n_train]).transpose(1, 2)
        return h + self.mlp(self.norms[2](h))


class PFN(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4, hidden: int = 256, layers: int = 4, max_classes: int = 10,
                 col_norm: bool = True, scale_emb: bool = False):
        super().__init__()
        self.config = dict(dim=dim, heads=heads, hidden=hidden, layers=layers, max_classes=max_classes, col_norm=col_norm,
                           scale_emb=scale_emb)
        self.max_classes, self.col_norm = max_classes, col_norm
        self.x_enc = nn.Linear(1, dim)
        self.s_enc = nn.Linear(1, dim) if scale_emb else None
        self.y_enc = nn.Embedding(max_classes + 1, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, hidden) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.dec = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, max_classes))

    def forward(self, x: torch.Tensor, y_train: torch.Tensor, n_classes: int) -> torch.Tensor:
        """x: (B, rows, features) with the n_train labelled rows first; y_train: (B, n_train) in [0, n_classes).
        Returns logits (B, rows - n_train, n_classes)."""
        n_train = y_train.shape[1]
        sd = x[:, :n_train].std(1, keepdim=True)
        if self.col_norm:
            x = (x - x[:, :n_train].mean(1, keepdim=True)) / (sd + 1e-6)
        x = self.x_enc(x.clamp(-50, 50).unsqueeze(-1))
        if self.s_enc is not None:  # column scale relative to the largest column, so scale information survives col_norm
            x = x + self.s_enc(torch.log(sd / sd.amax(-1, keepdim=True) + 1e-6).unsqueeze(-1))
        y = torch.full(x.shape[:2], self.max_classes, device=x.device, dtype=torch.long)
        y[:, :n_train] = y_train
        h = torch.cat([x, self.y_enc(y).unsqueeze(2)], 2)
        for block in self.blocks:
            h = block(h, n_train)
        return self.dec(self.norm(h[:, n_train:, -1]))[..., :n_classes]

    def save(self, path, **meta):
        torch.save({"config": self.config, "state": self.state_dict(), **meta}, path)


class RowBlock(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(2))
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, h: torch.Tensor, n_train: int) -> torch.Tensor:  # h: (B, rows, dim)
        a = self.norms[0](h)
        h = h + self.attn(a, a[:, :n_train])
        return h + self.mlp(self.norms[1](h))


class RowPFN(nn.Module):
    """Patient-level tokens (TabPFN v1 style): one token per row from its first k_max ordered principal-component
    scores (zero-padded), plus a class embedding on labelled rows; every row attends to the labelled rows only.
    Relies on the PCA representation: columns are ordered by variance and carry their relative scale."""

    def __init__(self, dim: int = 256, heads: int = 8, hidden: int = 512, layers: int = 6, max_classes: int = 10,
                 k_max: int = 128):
        super().__init__()
        self.config = dict(arch="row", dim=dim, heads=heads, hidden=hidden, layers=layers, max_classes=max_classes,
                           k_max=k_max)
        self.max_classes, self.k_max = max_classes, k_max
        self.x_enc = nn.Sequential(nn.Linear(k_max, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.y_enc = nn.Embedding(max_classes + 1, dim)
        self.blocks = nn.ModuleList(RowBlock(dim, heads, hidden) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.dec = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, max_classes))

    def forward(self, x: torch.Tensor, y_train: torch.Tensor, n_classes: int) -> torch.Tensor:
        n_train = y_train.shape[1]
        x = F.pad(x[..., : self.k_max].clamp(-50, 50), (0, max(0, self.k_max - x.shape[-1])))
        y = torch.full(x.shape[:2], self.max_classes, device=x.device, dtype=torch.long)
        y[:, :n_train] = y_train
        h = self.x_enc(x) + self.y_enc(y)
        for block in self.blocks:
            h = block(h, n_train)
        return self.dec(self.norm(h[:, n_train:]))[..., :n_classes]

    save = PFN.save


ARCHS = {"cell": PFN, "row": RowPFN}


def build(config: dict) -> nn.Module:
    config = dict(config)
    return ARCHS[config.pop("arch", "cell")](**config)


def load(path, device="cuda") -> nn.Module:
    ck = torch.load(path, map_location=device, weights_only=True)
    model = build(ck["config"]).to(device)
    model.load_state_dict(ck["state"])
    return model.eval()
