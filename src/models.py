"""Models (Step 8, Person B).

log-mel (B, 1, 64, 251) -> causal CNN -> (B, 62, 64) -> memory block -> (B, 62, 3) frame logits
                                                     -> log-mean-exp over time -> (B, 3) clip logits

Memory blocks (all residual: x + block(LayerNorm(x))):
  P  per-frame MLP, no memory
  G  GRU
  L  SSM with fixed (learned, input-independent) delta, B, C        SSM(selective=False)
  M  Mamba-style selective SSM: delta, B, C computed from each frame SSM(selective=True)

L and M share everything else (input projection, causal depthwise conv, gate, A, D,
output projection), so the only difference is whether delta/B/C depend on the input.
Everything is causal: no output frame depends on future input.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_MELS, D_MODEL, N_TARGETS = 64, 64, 3


# ------------------------------------------------------------------ causal CNN
class CausalConvBlock(nn.Module):
    """3x3 conv, padding: symmetric in frequency, LEFT ONLY in time; BN; ReLU; pool."""

    def __init__(self, cin, cout, pool):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel_size=3, padding=0)
        self.bn = nn.BatchNorm2d(cout)
        self.pool = nn.MaxPool2d(pool) if pool != (1, 1) else nn.Identity()

    def forward(self, x):                       # x: (B, C, F, T)
        x = F.pad(x, (2, 0, 1, 1))              # (time_left, time_right, freq_low, freq_high)
        return self.pool(F.relu(self.bn(self.conv(x))))


class CausalCNN(nn.Module):
    """(B, 1, 64, 251) -> (B, 62, 64). Time pooling 2 x 2 = x4 (80 ms per output frame)."""

    def __init__(self, channels=(16, 32, 64)):
        super().__init__()
        c1, c2, c3 = channels
        self.blocks = nn.Sequential(
            CausalConvBlock(1, c1, (2, 2)),     # 64 x 251 -> 32 x 125
            CausalConvBlock(c1, c2, (2, 2)),    # 32 x 125 -> 16 x 62
            CausalConvBlock(c2, c3, (2, 1)),    # 16 x 62  ->  8 x 62
        )

    def forward(self, x):
        x = self.blocks(x)                      # (B, 64, 8, 62)
        return x.mean(dim=2).transpose(1, 2)    # average frequency -> (B, 62, 64)


# ------------------------------------------------------------------ memory blocks
class FrameMLP(nn.Module):
    """P: the same MLP applied to every frame independently (no memory)."""

    def __init__(self, d=D_MODEL, hidden=112):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, d))

    def forward(self, x):
        return self.net(x)


class GRUBlock(nn.Module):
    """G: unidirectional GRU (causal by construction)."""

    def __init__(self, d=D_MODEL):
        super().__init__()
        self.gru = nn.GRU(d, d, batch_first=True)

    def forward(self, x):
        return self.gru(x)[0]


class SSM(nn.Module):
    """Mamba-style block. selective=True -> M, selective=False -> L.

    h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * u_t
    y_t = C_t . h_t + D * u_t
    M: delta_t, B_t, C_t computed from frame t.   L: delta, B, C learned constants.
    """

    def __init__(self, d=D_MODEL, expand=1.75, d_state=16, d_conv=4, dt_rank=4, selective=True,
                 dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        self.selective, self.d_state, self.dt_rank = selective, d_state, dt_rank
        E = self.d_inner = int(expand * d)
        self.in_proj = nn.Linear(d, 2 * E)                        # u and gate z
        self.conv = nn.Conv1d(E, E, d_conv, groups=E)             # causal depthwise (left pad)
        self.d_conv = d_conv
        # A: negative real, S4D-real init; D: skip
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(E, 1))
        self.D = nn.Parameter(torch.ones(E))
        # delta init: softplus^-1 of log-uniform values in [dt_min, dt_max]
        dt = torch.exp(torch.rand(E) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt_bias = dt + torch.log(-torch.expm1(-dt))
        if selective:
            self.x_proj = nn.Linear(E, dt_rank + 2 * d_state, bias=False)
            self.dt_proj = nn.Linear(dt_rank, E)
            with torch.no_grad():
                self.dt_proj.bias.copy_(dt_bias)
        else:
            self.dt_bias = nn.Parameter(dt_bias)
            self.B = nn.Parameter(torch.randn(E, d_state) / math.sqrt(d_state))
            self.C = nn.Parameter(torch.randn(E, d_state) / math.sqrt(d_state))
        self.out_proj = nn.Linear(E, d)
        self.record_delta = False
        self.last_delta = None                                    # (B, T, E) when record_delta
        # Step 17 intervention (inference only, M): None = normal; "mean" = delta replaced by its mean over
        # time (per item and channel); "shuffle" = delta frames randomly permuted over time (per item).
        self.delta_mode = None
        self.shuffle_seed = 0

    def forward(self, x):                                         # x: (B, T, d)
        Bsz, T, _ = x.shape
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self.conv(F.pad(u.transpose(1, 2), (self.d_conv - 1, 0))).transpose(1, 2))  # (B,T,E)
        A = -torch.exp(self.A_log)                                # (E, N)
        if self.selective:
            dt_r, Bm, Cm = self.x_proj(u).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
            delta = F.softplus(self.dt_proj(dt_r))                # (B, T, E)
            Bm, Cm = Bm.unsqueeze(2), Cm.unsqueeze(2)             # (B, T, 1, N) shared over channels
        else:
            delta = F.softplus(self.dt_bias).expand(Bsz, T, -1)   # same at every frame
            Bm, Cm = self.B.expand(Bsz, T, -1, -1), self.C.expand(Bsz, T, -1, -1)  # (B, T, E, N)
        if self.delta_mode == "mean":
            delta = delta.mean(1, keepdim=True).expand(-1, T, -1)
        elif self.delta_mode == "shuffle":
            g = torch.Generator().manual_seed(self.shuffle_seed)
            perm = torch.argsort(torch.rand(Bsz, T, generator=g), dim=1).to(delta.device)   # (B, T)
            delta = torch.gather(delta, 1, perm.unsqueeze(-1).expand(-1, -1, delta.shape[-1]))
        if self.record_delta:
            self.last_delta = delta.detach()
        dA = torch.exp(delta.unsqueeze(-1) * A)                   # (B, T, E, N)
        dBu = delta.unsqueeze(-1) * Bm * u.unsqueeze(-1)          # (B, T, E, N)
        h = torch.zeros(Bsz, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):                                        # 62 steps: a plain scan is fine
            h = dA[:, t] * h + dBu[:, t]
            ys.append((h * Cm[:, t]).sum(-1))
        y = torch.stack(ys, dim=1) + self.D * u
        return self.out_proj(y * F.silu(z))


# ------------------------------------------------------------------ full model
def log_mean_exp(z, dim=1):
    return torch.logsumexp(z, dim=dim) - math.log(z.shape[dim])


class Detector(nn.Module):
    """Causal CNN + residual memory block + per-frame head + log-mean-exp pooling."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.cnn = CausalCNN()
        self.norm = nn.LayerNorm(D_MODEL)
        self.block = {
            "P": lambda: FrameMLP(),
            "G": lambda: GRUBlock(),
            "L": lambda: SSM(selective=False),
            "M": lambda: SSM(selective=True),
        }[kind]()
        self.head = nn.Linear(D_MODEL, N_TARGETS)

    def forward(self, x):
        """x: (B, 1, 64, frames) -> clip logits (B, 3), frame logits (B, T, 3)."""
        h = self.cnn(x)
        h = h + self.block(self.norm(h))
        frame = self.head(h)
        return log_mean_exp(frame, dim=1), frame


MODEL_KINDS = ["P", "G", "L", "M"]


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def check_causal(model, frames=251, cut=120, seed=0):
    """Change input frames >= cut; every output frame that only sees input < cut must not change.

    Output frame j summarises input frames up to 4j+3 (x4 time pooling), so frames with
    4j+3 < cut must be identical. Returns (ok, first changed output frame).
    """
    g = torch.Generator().manual_seed(seed)
    was = model.training
    model.eval()
    x = torch.randn(2, 1, N_MELS, frames, generator=g)
    x2 = x.clone()
    x2[..., cut:] += torch.randn(x2[..., cut:].shape, generator=g)
    a, b = model(x)[1], model(x2)[1]
    changed = (a - b).abs().amax(dim=(0, 2)) > 1e-6
    first = int(changed.nonzero()[0]) if changed.any() else None
    safe = [j for j in range(a.shape[1]) if 4 * j + 3 < cut]
    model.train(was)
    return (not changed[safe].any().item()), first
