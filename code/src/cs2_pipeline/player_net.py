"""Permutation-invariant Mirage models on matched current-player and V1 inputs."""

from __future__ import annotations

import torch
from torch import nn


class PlayerEncoder(nn.Module):
    def __init__(self, v1_width: int, player_width: int, max_players: int, width: int) -> None:
        super().__init__()
        self.v1_width = v1_width
        self.player_width = player_width
        self.max_players = max_players
        self.player = nn.Sequential(nn.Linear(player_width, width), nn.GELU())
        self.round = nn.Linear(v1_width, width)

    def forward(self, current: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        players = current[:, self.v1_width :].reshape(-1, self.max_players, self.player_width)
        round_token = self.round(current[:, : self.v1_width])
        sides = players[..., :2] > 0.5
        return self.player(players), round_token, sides


class PlayerTransformer(nn.Module):
    def __init__(self, v1_width: int, player_width: int, max_players: int, config: dict) -> None:
        super().__init__()
        width = config["hidden_dim"]
        self.encoder = PlayerEncoder(v1_width, player_width, max_players, width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=width,
                nhead=config["heads"],
                dim_feedforward=config["feed_forward_dim"],
                dropout=config["dropout"],
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config["layers"])
        )
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, 1)

    def forward(self, snapshots: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        players, round_token, sides = self.encoder(snapshots[:, -1])
        tokens = torch.cat((players, round_token[:, None]), dim=1)
        player_mask = ~sides.any(dim=-1)
        mask = torch.cat((player_mask, torch.zeros_like(player_mask[:, :1])), dim=1)
        for block in self.blocks:
            tokens = block(tokens, src_key_padding_mask=mask)
        return self.readout(self.norm(tokens[:, -1])).squeeze(-1)


class PlayerPoolingMLP(nn.Module):
    def __init__(
        self,
        v1_width: int,
        player_width: int,
        max_players: int,
        width: int,
        config: dict,
    ) -> None:
        super().__init__()
        self.encoder = PlayerEncoder(v1_width, player_width, max_players, width)
        hidden = config["hidden_dim"]
        self.mix = nn.Sequential(
            nn.Linear(5 * width, hidden), nn.GELU(), nn.Dropout(config["dropout"])
        )
        self.readout = nn.Linear(hidden, 1)

    def forward(self, snapshots: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        players, round_token, sides = self.encoder(snapshots[:, -1])
        members = sides.unsqueeze(-1)
        counts = members.sum(dim=1)
        grouped = players.unsqueeze(2)
        averages = (grouped * members).sum(dim=1) / counts.clamp_min(1)
        maximum = grouped.masked_fill(~members, -torch.inf).amax(dim=1)
        maximum = maximum.masked_fill(counts == 0, 0.0)
        merged = torch.cat((round_token, averages.flatten(1), maximum.flatten(1)), dim=1)
        return self.readout(self.mix(merged)).squeeze(-1)
