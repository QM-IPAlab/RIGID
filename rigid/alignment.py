"""Two-view attention distillation from a frozen VGGT teacher."""

from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


class QKProjector(nn.Module):
    """Project visual tokens to one query or key vector per patch."""

    def __init__(self, llm_dim: int, head_dim: int) -> None:
        super().__init__()
        hidden = 2 * head_dim
        self.vlm_norm = nn.LayerNorm(llm_dim)
        self.fc1 = nn.Linear(llm_dim, hidden, bias=True)
        self.act_fn1 = nn.GELU()
        self.fc2 = nn.Linear(hidden, head_dim, bias=True)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.vlm_norm(x)
        return self.fc2(self.act_fn1(self.fc1(x)))


@lru_cache(maxsize=4)
def _grid_cost_matrix(n: int, device: str) -> torch.Tensor:
    """Pairwise Euclidean distances normalized by the grid diagonal."""
    side = round(n**0.5)
    if side * side != n:
        raise ValueError("Expected a square patch grid")
    axis = torch.arange(side, device=device, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    coords = torch.stack([y.flatten(), x.flatten()], dim=-1)
    cost = torch.cdist(coords, coords, p=2)
    return cost / (cost.max() + 1e-8)


def _sinkhorn_ot(
    p: torch.Tensor, q: torch.Tensor, cost: torch.Tensor, reg: float, max_iter: int
) -> torch.Tensor:
    """Return one transport cost per row without materializing the transport plans."""
    kernel = torch.exp(-cost / reg)
    u = torch.full_like(p, 1.0 / p.shape[-1])
    # The Euclidean cost and its Gibbs kernel are symmetric.
    for _ in range(max_iter):
        v = q / (u @ kernel.T + 1e-8)
        u = p / (v @ kernel.T + 1e-8)
    return (u * (v @ (kernel * cost).T)).sum(dim=-1)


def transport(student, teacher):
    """Mean 2D Sinkhorn cost over the query patches, computed in FP32."""
    n = student.shape[-1]

    def rows(prob):
        x = prob.float().clamp_min(1e-8).reshape(-1, n)
        return x / x.sum(-1, keepdim=True)

    cost = _grid_cost_matrix(n, str(student.device))
    return _sinkhorn_ot(
        rows(student), rows(teacher), cost, reg=0.05, max_iter=50
    ).mean()


def teacher_maps(weights, offset, patches):
    """Remove each view's special tokens and match the student's patch count."""
    width = weights.size(-1) // 2
    views = (slice(offset, width), slice(width + offset, 2 * width))
    for a, b in ((0, 1), (0, 0), (1, 1)):
        block = weights[:, views[a], views[b]]
        resized = F.interpolate(
            block[:, None].float(),
            size=(patches, patches),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        yield (resized / resized.sum(-1, keepdim=True).clamp_min(1e-8)).to(
            weights.dtype
        )


class Alignment(nn.Module):
    def __init__(self, llm_dim, head_dim):
        super().__init__()
        self.q_proj = QKProjector(llm_dim, head_dim)
        self.k_proj = QKProjector(llm_dim, head_dim)

    def forward(self, tokens, weights, offset):
        with torch.autocast(
            tokens.device.type, dtype=torch.bfloat16, enabled=tokens.is_cuda
        ):
            q = self.q_proj(tokens).chunk(2, dim=1)
            k = self.k_proj(tokens).chunk(2, dim=1)
        scale = q[0].size(-1) ** -0.5
        targets = teacher_maps(weights.detach(), offset, q[0].size(1))
        losses = []
        for a, b in ((0, 1), (0, 0), (1, 1)):
            logits = (q[a] @ k[b].transpose(-1, -2)) * scale
            losses.append(transport(logits.softmax(dim=-1), next(targets)))
        cross, agent, wrist = losses
        return cross + (agent + wrist) / 2


class Teacher(nn.Module):
    """Read the post-softmax attention via VGGT's dropout input in eval mode."""

    def __init__(self, path):
        super().__init__()
        from vggt.models.vggt import VGGT

        self.model = VGGT(
            enable_camera=False,
            enable_point=False,
            enable_depth=False,
            enable_track=False,
            feature_only=True,
        )
        state = torch.load(path, map_location="cpu", weights_only=True)
        missing, _ = self.model.load_state_dict(state, strict=False)
        if missing:
            raise ValueError(f"Incomplete VGGT checkpoint, missing {missing[:3]}")
        self.model.requires_grad_(False).eval()
        attention = self.model.aggregator.global_blocks[12].attn
        self.head_dim = attention.head_dim
        attention.fused_attn = False
        attention.attn_drop.register_forward_pre_hook(self._capture)

    def _capture(self, module, inputs):
        self.weights = inputs[0].mean(dim=1)

    @torch.no_grad()
    def forward(self, images):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            offset = self.model(images)["patch_start_idx"]
        weights = self.weights
        del self.weights
        return weights, offset
