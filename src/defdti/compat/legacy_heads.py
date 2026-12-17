"""Historical Round-1 optional neural graph-context and bounded-KGE heads.

Retained strictly for backward compatibility with historical pair-model
checkpoints (``defdti.compat.load_legacy_checkpoint``) and legacy CLI tests.

The published DEF-DTI manuscript (Stage 2 training-label neighborhood combiner
and Stage 3 coverage-masked additive linear KGE residual plus validation
temperature scaling) is implemented in :mod:`defdti.defdti` and
:mod:`defdti.calibration`, paired with the frozen Stage 1 pair-level HCA
encoder in :mod:`defdti.model` and :mod:`defdti.defdti_pair`.
"""

from __future__ import annotations

import torch
from torch import nn

from defdti.config import ModelConfig


def build_pair_features(
    molecule_features: torch.Tensor,
    protein_features: torch.Tensor,
) -> torch.Tensor:
    return torch.cat(
        [
            molecule_features,
            protein_features,
            torch.abs(molecule_features - protein_features),
            molecule_features * protein_features,
        ],
        dim=-1,
    )


class GraphContextSupport(nn.Module):
    """Historical optional linear graph-context logit head."""

    def __init__(self, graph_dim: int) -> None:
        super().__init__()
        self.logit_head = nn.Linear(graph_dim, 1, bias=False)
        nn.init.xavier_uniform_(self.logit_head.weight)

    def forward(
        self,
        graph_context: torch.Tensor | None,
        available: torch.Tensor,
        *,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if graph_context is None:
            return torch.zeros_like(reference)
        graph_context = graph_context.to(device=reference.device, dtype=reference.dtype)
        return self.logit_head(graph_context).squeeze(-1) * available


def _zero_init_last_linear(module: nn.Module) -> None:
    for layer in reversed(list(module.modules())):
        if isinstance(layer, nn.Linear):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
            return


class AuxiliaryScoreAdapter(nn.Module):
    """Historical auxiliary score adapter for Round-1 checkpoint compatibility."""

    def __init__(
        self,
        pair_feature_dim: int,
        hidden_dim: int,
        initial_scale: float,
        dropout: float,
        gate_bias: float,
    ) -> None:
        super().__init__()
        input_dim = pair_feature_dim + 2
        self.base_scale = nn.Parameter(torch.tensor(float(initial_scale), dtype=torch.float32))
        self.residual = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim // 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim // 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        _zero_init_last_linear(self.residual)
        _zero_init_last_linear(self.gate)
        last = self.gate[-1]
        assert isinstance(last, nn.Linear)
        nn.init.constant_(last.bias, gate_bias)

    def forward(
        self,
        pair_features: torch.Tensor,
        score: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = torch.cat(
            [pair_features, score.unsqueeze(-1), mask.unsqueeze(-1)], dim=-1
        )
        gate = torch.sigmoid(self.gate(inputs).squeeze(-1)) * mask
        residual = self.residual(inputs).squeeze(-1)
        return gate * (self.base_scale * score + residual), gate


class FusionCalibrationHead(nn.Module):
    """Historical calibration head for Round-1 checkpoint compatibility."""

    def __init__(self, pair_feature_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(pair_feature_dim + 7, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim // 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        _zero_init_last_linear(self.net)

    def forward(
        self,
        pair_features: torch.Tensor,
        base_logits: torch.Tensor,
        kge_component: torch.Tensor,
        kge_gate: torch.Tensor,
        normalized_kge: torch.Tensor,
    ) -> torch.Tensor:
        zero = torch.zeros_like(base_logits)
        inputs = torch.cat(
            [
                pair_features,
                base_logits.unsqueeze(-1),
                zero.unsqueeze(-1),
                kge_component.unsqueeze(-1),
                zero.unsqueeze(-1),
                kge_gate.unsqueeze(-1),
                zero.unsqueeze(-1),
                normalized_kge.unsqueeze(-1),
            ],
            dim=-1,
        )
        return self.net(inputs).squeeze(-1)


class ConfidenceMarginKGERefinement(nn.Module):
    """Historical bounded KGE head (retained only for Round-1 checkpoint compatibility).

    For the published DEF-DTI Stage 3 coverage-masked linear KGE residual,
    see :mod:`defdti.defdti`.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        pair_dim = int(config.projection_dim) * 4
        self.adapter = AuxiliaryScoreAdapter(
            pair_feature_dim=pair_dim,
            hidden_dim=config.kge_hidden_dim,
            initial_scale=config.kge_initial_scale,
            dropout=config.kge_dropout,
            gate_bias=config.kge_adapter_gate_bias,
        )
        self.calibration = FusionCalibrationHead(
            pair_feature_dim=pair_dim,
            hidden_dim=config.kge_hidden_dim,
            dropout=config.kge_dropout,
        )
        self.register_buffer("norm_mean", torch.tensor(float(config.kge_norm_mean)))
        self.register_buffer("norm_std", torch.tensor(float(config.kge_norm_std)))
        self.norm_min_std = float(config.kge_norm_min_std)
        self.residual_shrink = float(config.kge_residual_shrink)
        self.residual_bound = float(config.kge_residual_bound)
        self.margin_bias = float(config.confidence_margin_bias)
        self.margin_temperature = max(float(config.confidence_margin_temperature), 1e-6)

    def confidence_gate(
        self,
        base_logits: torch.Tensor,
        available: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.margin_bias - base_logits.abs() / self.margin_temperature
        return torch.sigmoid(logits) * available

    def bound_residual(self, residual: torch.Tensor) -> torch.Tensor:
        bound = max(self.residual_bound, 1e-8)
        return bound * torch.tanh(residual / bound)

    def forward(
        self,
        base_logits: torch.Tensor,
        molecule_features: torch.Tensor,
        protein_features: torch.Tensor,
        kge_score: torch.Tensor | None,
        available: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if kge_score is None:
            zero = torch.zeros_like(base_logits)
            return base_logits, zero, zero
        kge_score = kge_score.to(device=base_logits.device, dtype=base_logits.dtype).view(-1)
        std = self.norm_std.to(base_logits).clamp_min(self.norm_min_std)
        normalized = (kge_score - self.norm_mean.to(base_logits)) / std
        pair_features = build_pair_features(molecule_features, protein_features)
        component, adapter_gate = self.adapter(pair_features, normalized, available)
        calibration = self.calibration(
            pair_features, base_logits, component, adapter_gate, normalized
        )
        candidate = (component + calibration) * available
        confidence_gate = self.confidence_gate(base_logits, available)
        post_gate = candidate * confidence_gate * self.residual_shrink
        bounded = self.bound_residual(post_gate)
        return base_logits + bounded, bounded, confidence_gate
