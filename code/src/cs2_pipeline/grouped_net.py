"""Current-snapshot models with separate CT, T, difference, and global projections."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class GroupedProjection(nn.Module):
    """Project each column group, with optional zero-initialized history contributions."""

    def __init__(self, groups: Sequence[Sequence[int]], width: int) -> None:
        super().__init__()
        self.width = width
        self.sizes = [len(group) for group in groups]
        self.register_buffer(
            "order", torch.tensor([i for group in groups for i in group]), persistent=False
        )
        self.base = nn.ModuleList(nn.Linear(size, width) for size in self.sizes)
        self.history = nn.ModuleDict()

    def add_history(self, groups: Sequence[Sequence[int]]) -> None:
        for i, group in enumerate(groups):
            if group:
                key = str(i)
                self.register_buffer(f"extra_{key}", torch.tensor(group), persistent=False)
                self.history[key] = nn.Linear(len(group), self.width, bias=False)
                nn.init.zeros_(self.history[key].weight)

    def forward(self, current: torch.Tensor) -> torch.Tensor:
        chunks = current.index_select(1, self.order).split(self.sizes, dim=1)
        tokens = [project(chunk) for project, chunk in zip(self.base, chunks, strict=True)]
        for i, project in self.history.items():
            tokens[int(i)] = tokens[int(i)] + project(
                current.index_select(1, getattr(self, f"extra_{i}"))
            )
        return torch.stack(tokens, dim=1)


class GroupedTransformer(nn.Module):
    """Let the final global token attend to all four tokens at the prediction tick."""

    def __init__(self, groups: Sequence[Sequence[int]], spec: dict) -> None:
        super().__init__()
        width = spec["hidden_dim"]
        self.projection = GroupedProjection(groups, width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=width,
                nhead=spec["heads"],
                dim_feedforward=spec["feed_forward_dim"],
                dropout=spec["dropout"],
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(spec["layers"])
        )
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, 1)

    def forward(self, snapshots: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        tokens = self.projection(snapshots[:, -1])
        for block in self.blocks:
            tokens = block(tokens)
        return self.readout(self.norm(tokens[:, -1])).squeeze(-1)


class GroupedMLP(nn.Module):
    """Use the same projections as the Transformer and mix them with a dense layer."""

    def __init__(self, groups: Sequence[Sequence[int]], width: int, spec: dict) -> None:
        super().__init__()
        self.projection = GroupedProjection(groups, width)
        hidden = spec["hidden_dim"]
        self.mix = nn.Sequential(
            nn.Linear(len(groups) * width, hidden), nn.GELU(), nn.Dropout(spec["dropout"])
        )
        self.readout = nn.Linear(hidden, 1)

    def forward(self, snapshots: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        tokens = self.projection(snapshots[:, -1])
        return self.readout(self.mix(tokens.flatten(1))).squeeze(-1)
