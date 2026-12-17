"""Frozen typed evidence-acquisition model used by AdaRelate.

The expensive experts in this module operate only on hard-selected targets during
inference.  A dense region/channel teacher is explicitly training-only.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .geometry import SEED_CHANNELS, default_channel_coordinates


REGION = 0
CHANNEL = 1
RELATION = 2
STOP = 3


def _variant_contract(
    *,
    train_behavior: str,
    inference_behavior: str,
    available_actions: list[str],
    forced_budget: int,
    losses_enabled: list[str],
    checkpoint_compatibility: str,
    paper_label: str,
    quality_mode: str = "dual",
    anchor_mode: str = "fitted",
    relation_score_mode: str = "state_conditioned",
    teacher_enabled: bool = True,
    reward_mode: str = "dense_loss_drop",
    prefix_safety_weight: float = 0.35,
    actor_critic: bool = True,
    static_supervised_router: bool = False,
    dense_relation_control: bool = False,
    native_hierarchy: bool = True,
    force_relation_at_budget: bool = True,
    graph_legality: bool = True,
) -> dict[str, object]:
    """Return the complete, JSON-serialisable behavior contract for a variant."""
    return {
        "train_behavior": train_behavior,
        "inference_behavior": inference_behavior,
        "available_actions": available_actions,
        "forced_budget": forced_budget,
        "losses_enabled": losses_enabled,
        "quality_mode": quality_mode,
        "anchor_mode": anchor_mode,
        "relation_score_mode": relation_score_mode,
        "teacher_enabled": teacher_enabled,
        "reward_mode": reward_mode,
        "prefix_safety_weight": prefix_safety_weight,
        "actor_critic": actor_critic,
        "static_supervised_router": static_supervised_router,
        "dense_relation_control": dense_relation_control,
        "native_hierarchy": native_hierarchy,
        "force_relation_at_budget": force_relation_at_budget,
        "graph_legality": graph_legality,
        "checkpoint_compatibility": checkpoint_compatibility,
        "paper_label": paper_label,
    }


_ADAPTIVE_LOSSES = [
    "prefix", "prefix_safety", "teacher", "distillation", "actor", "critic"
]


VARIANT_REGISTRY = {
    "adaptive": _variant_contract(
        train_behavior="sequential actor-critic with training-only teacher",
        inference_behavior="state-conditioned hard hierarchical acquisition",
        available_actions=["region", "channel", "relation", "stop"],
        forced_budget=6, losses_enabled=_ADAPTIVE_LOSSES,
        checkpoint_compatibility="released and fresh matched",
        paper_label="Full AdaRelate",
    ),
    "adaptive_no_dual_quality": _variant_contract(
        train_behavior="adaptive fresh training with uniform initial channel weights",
        inference_behavior="adaptive acquisition without dual-quality initial modulation",
        available_actions=["region", "channel", "relation", "stop"],
        forced_budget=6, losses_enabled=_ADAPTIVE_LOSSES,
        quality_mode="uniform",
        checkpoint_compatibility="fresh-only",
        paper_label="w/o dual quality",
    ),
    "adaptive_no_fitted_anchor": _variant_contract(
        train_behavior="adaptive fresh training with fitted anchor disconnected",
        inference_behavior="overview-state logits plus dynamic evidence residual",
        available_actions=["region", "channel", "relation", "stop"],
        forced_budget=6, losses_enabled=_ADAPTIVE_LOSSES,
        anchor_mode="none",
        checkpoint_compatibility="fresh-only",
        paper_label="w/o fitted anchor",
    ),
    "adaptive_no_graph_legality": _variant_contract(
        train_behavior=(
            "sequential actor-critic with graph-dependency-free target legality"
        ),
        inference_behavior=(
            "state-conditioned hard acquisition without opened-region or "
            "opened-endpoint target prerequisites"
        ),
        available_actions=["region", "channel", "relation", "stop"],
        forced_budget=6, losses_enabled=_ADAPTIVE_LOSSES,
        graph_legality=False,
        checkpoint_compatibility="fresh-only",
        paper_label="w/o graph-consistent legality",
    ),
    "fixed_relation_ranking": _variant_contract(
        train_behavior="actor-critic with one learned fold-level relation ranking",
        inference_behavior=(
            "state-conditioned region/channel routing and fold-fixed relation ranking"
        ),
        available_actions=["region", "channel", "relation", "stop"],
        forced_budget=6, losses_enabled=_ADAPTIVE_LOSSES,
        relation_score_mode="fold_fixed",
        checkpoint_compatibility="fresh-only",
        paper_label="fold-fixed relation ranking",
    ),
    "adaptive_no_teacher": _variant_contract(
        train_behavior="sequential actor-critic without teacher calls or distillation",
        inference_behavior="state-conditioned hard hierarchical acquisition",
        available_actions=["region", "channel", "relation", "stop"],
        forced_budget=6,
        losses_enabled=["prefix", "prefix_safety", "actor", "critic"],
        teacher_enabled=False,
        checkpoint_compatibility="fresh-only",
        paper_label="w/o teacher guidance",
    ),
    "adaptive_terminal_reward": _variant_contract(
        train_behavior="actor-critic with terminal loss-drop classification reward",
        inference_behavior="state-conditioned hard hierarchical acquisition",
        available_actions=["region", "channel", "relation", "stop"],
        forced_budget=6, losses_enabled=_ADAPTIVE_LOSSES,
        reward_mode="terminal_loss_drop",
        checkpoint_compatibility="fresh-only",
        paper_label="terminal-reward actor-critic",
    ),
    "adaptive_no_prefix_safety": _variant_contract(
        train_behavior="adaptive training with raw prefix safety logged at zero weight",
        inference_behavior="state-conditioned hard hierarchical acquisition",
        available_actions=["region", "channel", "relation", "stop"],
        forced_budget=6,
        losses_enabled=["prefix", "prefix_safety_raw_only", "teacher", "distillation", "actor", "critic"],
        prefix_safety_weight=0.0,
        checkpoint_compatibility="fresh-only",
        paper_label="w/o prefix safety",
    ),
    "overview": _variant_contract(
        train_behavior="not separately trained",
        inference_behavior="stable anchor and zero-action residual only",
        available_actions=[], forced_budget=0, losses_enabled=[],
        teacher_enabled=False, actor_critic=False, native_hierarchy=False,
        force_relation_at_budget=False,
        checkpoint_compatibility="all frozen AdaRelate checkpoints",
        paper_label="overview (K=0)",
    ),
    "one_shot_topk": _variant_contract(
        train_behavior="teacher plus supervised static routing; no actor-critic",
        inference_behavior="all target scores fixed from the initial state",
        available_actions=["region", "channel", "relation"],
        forced_budget=6,
        losses_enabled=["prefix", "prefix_safety", "teacher", "distillation", "static_router"],
        actor_critic=False, static_supervised_router=True,
        checkpoint_compatibility="fresh matched only",
        paper_label="one-shot top-k",
    ),
    "no_rl_static": _variant_contract(
        train_behavior="teacher plus supervised router; no actor-critic",
        inference_behavior="state-conditioned hard routing without RL training",
        available_actions=["region", "channel", "relation"],
        forced_budget=6,
        losses_enabled=["prefix", "prefix_safety", "teacher", "distillation", "static_router"],
        actor_critic=False, static_supervised_router=True,
        checkpoint_compatibility="fresh matched only",
        paper_label="no RL/static",
    ),
    "fixed_graph": _variant_contract(
        train_behavior="fold-level global hierarchical path ranking",
        inference_behavior="one identical hierarchical path for every sample",
        available_actions=["region", "channel", "relation"],
        forced_budget=6,
        losses_enabled=["prefix", "prefix_safety", "teacher", "distillation", "static_router"],
        actor_critic=False, static_supervised_router=True,
        checkpoint_compatibility="fresh matched only",
        paper_label="global fixed hierarchical path",
    ),
    "dense_relations": _variant_contract(
        train_behavior="all 28 shared relation experts with mean aggregation",
        inference_behavior="all 28 region pairs evaluated for every sample",
        available_actions=["all_28_relations"], forced_budget=28,
        losses_enabled=["prefix", "prefix_safety", "teacher", "distillation"],
        actor_critic=False, dense_relation_control=True,
        native_hierarchy=False, force_relation_at_budget=False,
        checkpoint_compatibility="fresh matched only",
        paper_label="dense-28 relations",
    ),
    "no_relation": _variant_contract(
        train_behavior="sequential actor-critic with relation actions masked",
        inference_behavior="hard region/channel acquisition only",
        available_actions=["region", "channel", "stop"],
        forced_budget=6, losses_enabled=_ADAPTIVE_LOSSES,
        force_relation_at_budget=False,
        checkpoint_compatibility="fresh matched only",
        paper_label="no relation",
    ),
    "region_only": _variant_contract(
        train_behavior="region-only diagnostic",
        inference_behavior="region-only acquisition",
        available_actions=["region", "stop"], forced_budget=6,
        losses_enabled=_ADAPTIVE_LOSSES, native_hierarchy=False,
        force_relation_at_budget=False,
        checkpoint_compatibility="diagnostic only", paper_label="region only",
    ),
    "channel_only": _variant_contract(
        train_behavior="channel-only diagnostic",
        inference_behavior="channel-only acquisition without region prerequisite",
        available_actions=["channel", "stop"], forced_budget=6,
        losses_enabled=_ADAPTIVE_LOSSES, native_hierarchy=False,
        force_relation_at_budget=False,
        checkpoint_compatibility="diagnostic only", paper_label="channel only",
    ),
    "region_channel": _variant_contract(
        train_behavior="region/channel actor-critic diagnostic",
        inference_behavior="hierarchical region/channel acquisition",
        available_actions=["region", "channel", "stop"], forced_budget=6,
        losses_enabled=_ADAPTIVE_LOSSES, force_relation_at_budget=False,
        checkpoint_compatibility="diagnostic only", paper_label="region + channel",
    ),
    "random_hierarchical": _variant_contract(
        train_behavior="no training; frozen-reference forced replay",
        inference_behavior="same-type legal target replacement",
        available_actions=["region", "channel", "relation"],
        forced_budget=6, losses_enabled=[], teacher_enabled=False,
        actor_critic=False, native_hierarchy=False,
        force_relation_at_budget=False,
        checkpoint_compatibility="released-only",
        paper_label="random hierarchical replay",
    ),
}


@dataclass
class AdaptiveOutput:
    prefix_logits: Tensor
    actions: Tensor
    action_types: Tensor
    action_masks: Tensor
    candidate_logits: Tensor
    candidate_masks: Tensor
    candidate_class_logits: Tensor
    log_probs: Tensor
    entropies: Tensor
    values: Tensor
    costs: Tensor
    teacher_logits: Optional[Tensor]
    region_expert_calls: int
    channel_expert_calls: int
    relation_expert_calls: int
    teacher_region_calls: int
    teacher_channel_calls: int
    initial_channel_weights: Tensor
    initial_learned_quality: Tensor
    initial_robust_quality: Tensor
    initial_stable_modulation: Tensor
    anchor_logits: Tensor


@dataclass
class InitialStateOutput:
    state: Tensor
    channel_weights: Tensor
    learned_quality: Tensor
    robust_quality: Tensor
    stable_modulation: Tensor


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int, width: int, dropout: float = 0.10):
        super().__init__()
        hidden = max(48, width)
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.LayerNorm(width),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)


class TemporalSpectralExpert(nn.Module):
    """Shared deep temporal expert, invoked only for selected channels at inference."""

    def __init__(self, bands: int, width: int, dropout: float = 0.10):
        super().__init__()
        self.band_norm = nn.LayerNorm(bands)
        self.band_encoder = nn.Linear(bands, width)
        self.depthwise = nn.Conv1d(
            width, width, kernel_size=3, padding=1, groups=width
        )
        self.temporal_mix = nn.Conv1d(width, width, kernel_size=1)
        self.temporal_score = nn.Linear(width, 1)
        self.coordinate = nn.Sequential(
            nn.Linear(3, width), nn.Tanh(), nn.Linear(width, width, bias=False)
        )
        self.output = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(width, width), nn.LayerNorm(width),
        )

    def forward(self, sequence: Tensor, coordinate: Tensor) -> Tensor:
        if sequence.ndim != 3:
            raise ValueError("channel expert expects [N,time,bands]")
        features = F.gelu(self.band_encoder(self.band_norm(sequence)))
        convolution = features.transpose(1, 2)
        residual = self.temporal_mix(F.gelu(self.depthwise(convolution))).transpose(1, 2)
        features = features + residual
        attention = torch.softmax(self.temporal_score(features).squeeze(-1), dim=1)
        pooled = torch.einsum("nt,ntd->nd", attention, features)
        return self.output(pooled + self.coordinate(coordinate))


def _geometry_membership(coordinates: Tensor, regions: int) -> Tensor:
    """Assign sensors to deterministic scalp sectors used only as metadata."""
    if regions != 8:
        raise ValueError("AdaRelate defines eight scalp geometry regions")
    xy = coordinates[:, :2]
    xy = (xy - xy.mean(dim=0, keepdim=True)) / xy.std(
        dim=0, keepdim=True, unbiased=False
    ).clamp_min(1e-5)
    anchors = xy.new_tensor([
        [-1.20, 1.00], [0.00, 1.40], [1.20, 1.00],
        [-1.40, 0.00], [1.40, 0.00],
        [-1.20, -1.00], [0.00, -1.40], [1.20, -1.00],
    ])
    assignment = (xy[:, None] - anchors[None]).square().sum(dim=-1).argmin(dim=-1)
    membership = F.one_hot(assignment, num_classes=regions).transpose(0, 1).float()
    if torch.any(membership.sum(dim=1) == 0):
        raise RuntimeError("scalp geometry produced an empty region")
    return membership


def _anatomical_membership(channel_names: tuple[str, ...]) -> Tensor:
    """Seven coarse standard-montage regions used as cheap overview metadata."""
    membership = torch.zeros(7, len(channel_names))
    for channel, name in enumerate(channel_names):
        if name.endswith("z"):
            side = "mid"
        else:
            digits = "".join(character for character in name if character.isdigit())
            side = "mid" if not digits else ("left" if int(digits) % 2 else "right")
        if name.startswith(("Fp", "AF")) or (
            name.startswith("F") and not name.startswith(("FC", "FT"))
        ):
            if side == "left":
                membership[0, channel] = 1.0
            elif side == "right":
                membership[1, channel] = 1.0
            else:
                membership[0:2, channel] = 0.5
        elif name.startswith(("FT", "T", "TP")):
            membership[2 if side == "left" else 3, channel] = 1.0
        elif name.startswith(("FC", "C", "CP")):
            membership[4, channel] = 1.0
        elif name.startswith(("P", "PO")):
            membership[5, channel] = 1.0
        elif name.startswith(("O", "CB")):
            membership[6, channel] = 1.0
        else:
            raise ValueError(f"unmapped channel {name}")
    if not torch.allclose(membership.sum(dim=0), torch.ones(len(channel_names))):
        raise RuntimeError("anatomical membership must have unit column mass")
    return membership


class AdaRelate(nn.Module):
    """Acquire region, channel, and relation evidence under one learned policy."""

    VARIANTS = set(VARIANT_REGISTRY) - {"random_hierarchical"}

    def __init__(
        self,
        classes: int = 3,
        channels: int = 62,
        time: int = 10,
        bands: int = 5,
        width: int = 48,
        regions: int = 8,
        max_actions: int = 6,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.classes = classes
        self.channels = channels
        self.time = time
        self.bands = bands
        self.width = width
        self.regions = regions
        self.max_actions = max_actions
        coordinates = default_channel_coordinates()
        if coordinates.shape[0] != channels:
            raise ValueError("channel-coordinate count mismatch")
        membership = _geometry_membership(coordinates, regions)
        anatomical_membership = _anatomical_membership(SEED_CHANNELS)
        anatomical_pairs = torch.tensor([
            (left, right) for left in range(7) for right in range(left + 1, 7)
        ], dtype=torch.long)
        pairs = torch.tensor(
            [(left, right) for left in range(regions)
             for right in range(left + 1, regions)],
            dtype=torch.long,
        )
        channel_region = membership.argmax(dim=0)
        self.register_buffer("channel_coordinates", coordinates, persistent=True)
        self.register_buffer("region_membership", membership, persistent=True)
        self.register_buffer("channel_region", channel_region, persistent=True)
        self.register_buffer("region_pairs", pairs, persistent=True)
        self.register_buffer(
            "anatomical_membership", anatomical_membership, persistent=True
        )
        self.register_buffer("anatomical_pairs", anatomical_pairs, persistent=True)
        self.register_buffer(
            "input_mean", torch.zeros(1, channels, 1, bands), persistent=True
        )
        self.register_buffer(
            "input_scale", torch.ones(1, channels, 1, bands), persistent=True
        )

        # Six moment families per band: mean, standard deviation, extrema,
        # temporal slope, and first-difference energy.
        moment_dim = 6 * bands
        self.channel_sketch = ResidualMLP(moment_dim, width, dropout)
        self.coordinate_encoder = nn.Sequential(
            nn.Linear(3, width), nn.Tanh(), nn.Linear(width, width, bias=False)
        )
        self.channel_quality = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width // 2), nn.GELU(),
            nn.Linear(width // 2, 1),
        )
        stable_dim = channels * 2 * bands
        self.stable_norm = nn.LayerNorm(stable_dim)
        self.stable_projection = nn.Linear(stable_dim, width, bias=False)
        self.overview_state = ResidualMLP(4 * width, width, dropout)
        region_feature_dim = regions * 2 * bands
        self.register_buffer(
            "region_feature_mean", torch.zeros(region_feature_dim), persistent=True
        )
        self.register_buffer(
            "region_feature_scale", torch.ones(region_feature_dim), persistent=True
        )
        self.region_anchor = nn.Linear(region_feature_dim, classes)
        self.region_contribution = nn.Linear(width, 1)
        nn.init.zeros_(self.region_contribution.weight)
        nn.init.zeros_(self.region_contribution.bias)
        self.overview_logit_gain = nn.Parameter(torch.tensor(-0.5))
        self.teacher_logit_gain = nn.Parameter(torch.tensor(-0.5))
        stable_feature_dim = channels * 2 * bands + len(anatomical_pairs) * 3 * bands
        self.register_buffer(
            "stable_feature_mean", torch.zeros(stable_feature_dim), persistent=True
        )
        self.register_buffer(
            "stable_feature_scale", torch.ones(stable_feature_dim), persistent=True
        )
        self.register_buffer(
            "stable_anchor_enabled", torch.tensor(False), persistent=True
        )
        self.register_buffer(
            "stable_safe_residual_enabled", torch.tensor(False), persistent=True
        )
        self.register_buffer(
            "stable_dynamic_logit_cap", torch.tensor(0.0), persistent=True
        )
        local_feature_dim = channels * 2 * bands
        self.register_buffer(
            "session_local_feature_mean", torch.zeros(local_feature_dim),
            persistent=True,
        )
        self.register_buffer(
            "session_local_feature_scale", torch.ones(local_feature_dim),
            persistent=True,
        )
        self.register_buffer(
            "session_local_anchor_enabled", torch.tensor(False), persistent=True
        )
        self.register_buffer(
            "session_local_fusion_cap", torch.tensor(0.0), persistent=True
        )
        self.register_buffer(
            "session_local_uncertainty_power", torch.tensor(1.0), persistent=True
        )
        self.stable_anchor = nn.Linear(stable_feature_dim, classes)
        self.stable_channel_contribution = nn.Linear(width, 1)
        self.stable_relation_contribution = nn.Linear(width, 1)
        nn.init.zeros_(self.stable_channel_contribution.weight)
        nn.init.zeros_(self.stable_channel_contribution.bias)
        nn.init.zeros_(self.stable_relation_contribution.weight)
        nn.init.zeros_(self.stable_relation_contribution.bias)

        self.region_token_norm = nn.LayerNorm(width)
        self.relation_token = ResidualMLP(4 * width, width, dropout)
        self.type_embedding = nn.Embedding(3, width)
        self.candidate_key = nn.Linear(width, width, bias=False)
        self.candidate_prior = nn.Linear(width, 1)
        self.policy_query = nn.Linear(width, width, bias=False)
        self.operation_bias = nn.Parameter(torch.tensor([0.20, 0.00, -0.05]))
        self.stop_head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width // 2), nn.Tanh(),
            nn.Linear(width // 2, 1),
        )
        self.value_head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width // 2), nn.GELU(),
            nn.Linear(width // 2, 1),
        )

        # Shared expensive experts.  Target identity enters through raw target
        # content and continuous coordinates, never an index embedding.
        self.channel_expert = TemporalSpectralExpert(bands, width, dropout)
        self.region_expert = ResidualMLP(3 * time * bands + 3, width, dropout)
        self.relation_expert = ResidualMLP(
            4 * time * bands + 6 + 3 * bands, width, dropout
        )
        self.evidence_type = nn.Embedding(3, width)
        self.evidence_gate = nn.Sequential(
            nn.Linear(2 * width, width // 2), nn.GELU(),
            nn.Linear(width // 2, 1),
        )
        nn.init.constant_(self.evidence_gate[-1].bias, -2.0)
        self.state_cell = nn.GRUCell(width, width)
        self.state_norm = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, classes)
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        self.evidence_classifier = nn.Linear(width, classes, bias=False)
        nn.init.normal_(self.evidence_classifier.weight, std=1e-3)
        self.evidence_logit_gain = nn.Parameter(torch.full((3,), -1.0))

        # Dense teacher is training-only and uses the same shared experts.
        self.teacher_channel_score = nn.Sequential(
            nn.Linear(2 * width, width // 2), nn.GELU(),
            nn.Linear(width // 2, 1),
        )
        self.teacher_region_score = nn.Sequential(
            nn.Linear(2 * width, width // 2), nn.GELU(),
            nn.Linear(width // 2, 1),
        )
        self.teacher_fusion = ResidualMLP(3 * width, width, dropout)
        # Kept last so enabling this deployment-time calibration expert does
        # not shift the random initialisation of the frozen components.
        self.session_local_channel_anchor = nn.Linear(
            local_feature_dim, classes
        )
        # A fold-level learned ranking for the fixed-graph control.  It is
        # deliberately initialised without consuming RNG state so adding this
        # matched-baseline parameter cannot perturb the released adaptive path.
        self.fixed_candidate_score = nn.Parameter(
            torch.zeros(self.candidate_count)
        )

    @property
    def relation_count(self) -> int:
        return int(self.region_pairs.shape[0])

    @property
    def candidate_count(self) -> int:
        return self.regions + self.channels + self.relation_count + 1

    @property
    def stop_index(self) -> int:
        return self.candidate_count - 1

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def _moments(self, x: Tensor) -> Tensor:
        temporal_position = torch.linspace(
            -1.0, 1.0, self.time, device=x.device, dtype=x.dtype
        )
        slope = (x * temporal_position[None, None, :, None]).mean(dim=2)
        difference = (x[:, :, 1:] - x[:, :, :-1]).square().mean(dim=2).sqrt()
        return torch.cat([
            x.mean(dim=2), x.std(dim=2, unbiased=False),
            x.amax(dim=2), x.amin(dim=2), slope, difference,
        ], dim=-1)

    def _cheap_tokens(
        self, x: Tensor, coordinates: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        moments = self._moments(x)
        channel = self.channel_sketch(moments)
        coordinate = (coordinates - coordinates.mean(dim=0, keepdim=True))
        coordinate = coordinate / coordinate.std(
            dim=0, keepdim=True, unbiased=False
        ).clamp_min(1e-5)
        channel = self.region_token_norm(
            channel + self.coordinate_encoder(coordinate)[None]
        )
        membership = self.region_membership.to(device=x.device, dtype=x.dtype)
        normalized = membership / membership.sum(dim=1, keepdim=True).clamp_min(1.0)
        region = torch.einsum("rc,bcd->brd", normalized, channel)
        left = region[:, self.region_pairs[:, 0]]
        right = region[:, self.region_pairs[:, 1]]
        relation = self.relation_token(torch.cat([
            left, right, left * right, (left - right).abs()
        ], dim=-1))
        return channel, region, relation, moments

    def _initial_state(
        self,
        channel: Tensor,
        moments: Tensor,
        quality_mode: str = "dual",
    ) -> InitialStateOutput:
        if quality_mode not in {"dual", "uniform"}:
            raise ValueError(f"unknown quality mode {quality_mode}")
        learned_quality = torch.sigmoid(self.channel_quality(channel).squeeze(-1))
        variability = moments[:, :, self.bands:2 * self.bands].abs().mean(dim=-1)
        median = variability.median(dim=1, keepdim=True).values
        deviation = (variability - median).abs()
        scale = deviation.median(dim=1, keepdim=True).values.clamp_min(0.1)
        robust_quality = torch.exp(-deviation / (2.5 * scale)).clamp(0.05, 1.0)
        reliability = 0.5 * learned_quality + 0.5 * robust_quality
        if quality_mode == "dual":
            quality = torch.softmax(
                torch.log(reliability.clamp_min(1e-4)), dim=1
            )
            stable_modulation = 0.5 + reliability
        else:
            quality = torch.full_like(reliability, 1.0 / self.channels)
            stable_modulation = torch.ones_like(reliability)
        weighted = torch.einsum("bc,bcd->bd", quality, channel)
        # Stable low-variance evidence is retained as a dynamically
        # quality-modulated state feature, not a detached static logit anchor.
        stable = moments[:, :, :2 * self.bands]
        stable = stable * stable_modulation[:, :, None]
        stable = self.stable_projection(self.stable_norm(stable.flatten(1)))
        state = self.overview_state(torch.cat([
            channel.mean(dim=1), weighted, channel.amax(dim=1), stable
        ], dim=-1))
        return InitialStateOutput(
            state=state,
            channel_weights=quality,
            learned_quality=learned_quality,
            robust_quality=robust_quality,
            stable_modulation=stable_modulation,
        )

    def _region_overview_features(self, x: Tensor) -> Tensor:
        x = x * self.input_scale + self.input_mean
        membership = self.region_membership.to(device=x.device, dtype=x.dtype)
        normalized = membership / membership.sum(dim=1, keepdim=True).clamp_min(1.0)
        sequence = torch.einsum("rc,bctf->brtf", normalized, x)
        return torch.cat([
            sequence.mean(dim=2), sequence.std(dim=2, unbiased=False)
        ], dim=-1).flatten(1)

    def _region_anchor_logits(self, x: Tensor, region_token: Tensor) -> Tensor:
        feature = self._region_overview_features(x)
        standardized = (
            feature - self.region_feature_mean[None]
        ) / self.region_feature_scale[None].clamp_min(1e-6)
        contribution = 2.0 * torch.sigmoid(
            self.region_contribution(region_token).squeeze(-1)
        )
        standardized = standardized.reshape(
            x.shape[0], self.regions, 2 * self.bands
        ) * contribution[:, :, None]
        return self.region_anchor(standardized.flatten(1))

    @staticmethod
    def _correlation(first: Tensor, second: Tensor) -> Tensor:
        first = first - first.mean(dim=1, keepdim=True)
        second = second - second.mean(dim=1, keepdim=True)
        numerator = (first * second).mean(dim=1)
        denominator = torch.sqrt(
            (first.square().mean(dim=1) + 1e-4)
            * (second.square().mean(dim=1) + 1e-4)
        )
        return (numerator / denominator).clamp(-1.0, 1.0)

    def _stable_features_and_tokens(
        self, x: Tensor, channel_token: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        raw = x * self.input_scale + self.input_mean
        channel_feature = torch.cat([
            raw.mean(dim=2), raw.std(dim=2, unbiased=False)
        ], dim=-1)
        membership = self.anatomical_membership.to(device=x.device, dtype=x.dtype)
        normalized = membership / membership.sum(dim=1, keepdim=True).clamp_min(1.0)
        region_sequence = torch.einsum("rc,bctf->brtf", normalized, raw)
        region_token = torch.einsum("rc,bcd->brd", normalized, channel_token)
        left_index, right_index = self.anatomical_pairs.unbind(dim=1)
        left = region_sequence[:, left_index]
        right = region_sequence[:, right_index]
        zero = self._correlation(
            left.flatten(0, 1), right.flatten(0, 1)
        ).reshape(x.shape[0], -1, self.bands)
        forward = self._correlation(
            left[:, :, :-1].flatten(0, 1), right[:, :, 1:].flatten(0, 1)
        ).reshape(x.shape[0], -1, self.bands)
        backward = self._correlation(
            right[:, :, :-1].flatten(0, 1), left[:, :, 1:].flatten(0, 1)
        ).reshape(x.shape[0], -1, self.bands)
        connection = torch.cat([zero, forward, backward], dim=-1)
        left_token = region_token[:, left_index]
        right_token = region_token[:, right_index]
        pair_token = self.relation_token(torch.cat([
            left_token, right_token, left_token * right_token,
            (left_token - right_token).abs(),
        ], dim=-1))
        return channel_feature, connection, pair_token

    def _stable_anchor_logits(self, x: Tensor, channel_token: Tensor) -> Tensor:
        channel, connection, pair_token = self._stable_features_and_tokens(
            x, channel_token
        )
        feature = torch.cat([channel.flatten(1), connection.flatten(1)], dim=1)
        standardized = (
            feature - self.stable_feature_mean[None]
        ) / self.stable_feature_scale[None].clamp_min(1e-6)
        channel_count = self.channels * 2 * self.bands
        channel_feature = standardized[:, :channel_count].reshape(
            x.shape[0], self.channels, 2 * self.bands
        )
        connection_feature = standardized[:, channel_count:].reshape(
            x.shape[0], len(self.anatomical_pairs), 3 * self.bands
        )
        # For the SEED cross-session contract the discriminative anchor is an
        # immutable reference.  Dynamic channel and region-pair evidence is
        # expressed only by the separately capped acquisition residual below;
        # it may not silently rescale the fitted linear evidence itself.
        if bool(self.stable_safe_residual_enabled.item()):
            global_logits = self.stable_anchor(standardized)
            if not bool(self.session_local_anchor_enabled.item()):
                return global_logits
            local_feature = channel.flatten(1)
            local_standardized = (
                local_feature - self.session_local_feature_mean[None]
            ) / self.session_local_feature_scale[None].clamp_min(1e-6)
            local_logits = self.session_local_channel_anchor(
                local_standardized
            )
            global_probability = torch.softmax(global_logits, dim=1)
            local_probability = torch.softmax(local_logits, dim=1)
            top_two = global_probability.topk(2, dim=1).values
            uncertainty = (
                1.0 - (top_two[:, 0] - top_two[:, 1])
            ).pow(
                self.session_local_uncertainty_power.to(
                    device=x.device, dtype=x.dtype
                )
            )
            local_weight = (
                self.session_local_fusion_cap.to(
                    device=x.device, dtype=x.dtype
                ) * uncertainty
            ).clamp(0.0, 1.0)
            fused_probability = (
                (1.0 - local_weight[:, None]) * global_probability
                + local_weight[:, None] * local_probability
            )
            return fused_probability.clamp_min(1e-7).log()
        channel_gate = 2.0 * torch.sigmoid(
            self.stable_channel_contribution(channel_token).squeeze(-1)
        )
        connection_gate = 2.0 * torch.sigmoid(
            self.stable_relation_contribution(pair_token).squeeze(-1)
        )
        gated = torch.cat([
            (channel_feature * channel_gate[:, :, None]).flatten(1),
            (connection_feature * connection_gate[:, :, None]).flatten(1),
        ], dim=1)
        return self.stable_anchor(gated)

    def _compose_anchor_residual(
        self, anchor_logits: Tensor, dynamic_residual: Tensor
    ) -> Tensor:
        if bool(self.stable_safe_residual_enabled.item()):
            cap = self.stable_dynamic_logit_cap.to(
                device=dynamic_residual.device, dtype=dynamic_residual.dtype
            )
            return anchor_logits + cap * torch.tanh(dynamic_residual)
        return anchor_logits + dynamic_residual

    def _base_anchor_logits(
        self,
        x: Tensor,
        channel_token: Tensor,
        region_token: Tensor,
        anchor_mode: str = "fitted",
    ) -> Tensor:
        if anchor_mode == "none":
            return x.new_zeros(x.shape[0], self.classes)
        if anchor_mode != "fitted":
            raise ValueError(f"unknown anchor mode {anchor_mode}")
        if bool(self.stable_anchor_enabled.item()):
            return self._stable_anchor_logits(x, channel_token)
        return self._region_anchor_logits(x, region_token)

    @torch.no_grad()
    def set_region_anchor(
        self,
        input_mean: Tensor,
        input_scale: Tensor,
        feature_mean: Tensor,
        feature_scale: Tensor,
        coefficient: Tensor,
        intercept: Tensor,
    ) -> None:
        expected = self.regions * 2 * self.bands
        if feature_mean.shape != (expected,) or feature_scale.shape != (expected,):
            raise ValueError("region anchor feature scale contract mismatch")
        if coefficient.shape != (self.classes, expected):
            raise ValueError("region anchor coefficient contract mismatch")
        if intercept.shape != (self.classes,):
            raise ValueError("region anchor intercept contract mismatch")
        if input_mean.shape != self.input_mean.shape or input_scale.shape != self.input_scale.shape:
            raise ValueError("region anchor input normalization contract mismatch")
        self.input_mean.copy_(input_mean)
        self.input_scale.copy_(input_scale.clamp_min(1e-6))
        self.region_feature_mean.copy_(feature_mean)
        self.region_feature_scale.copy_(feature_scale.clamp_min(1e-6))
        self.region_anchor.weight.copy_(coefficient)
        self.region_anchor.bias.copy_(intercept)

    @torch.no_grad()
    def set_stable_anchor(
        self,
        feature_mean: Tensor,
        feature_scale: Tensor,
        coefficient: Tensor,
        intercept: Tensor,
    ) -> None:
        expected = self.stable_feature_mean.numel()
        if feature_mean.shape != (expected,) or feature_scale.shape != (expected,):
            raise ValueError("stable anchor feature scale contract mismatch")
        if coefficient.shape != (self.classes, expected):
            raise ValueError("stable anchor coefficient contract mismatch")
        self.stable_feature_mean.copy_(feature_mean)
        self.stable_feature_scale.copy_(feature_scale.clamp_min(1e-6))
        self.stable_anchor.weight.copy_(coefficient)
        self.stable_anchor.bias.copy_(intercept)
        self.stable_anchor_enabled.fill_(True)

    @torch.no_grad()
    def set_stable_safe_residual(self, logit_cap: float) -> None:
        """Protect the stable anchor with a bounded dynamic acquisition path."""
        if not math.isfinite(float(logit_cap)) or float(logit_cap) <= 0.0:
            raise ValueError("stable dynamic logit cap must be finite and positive")
        self.stable_dynamic_logit_cap.fill_(float(logit_cap))
        self.stable_safe_residual_enabled.fill_(True)

    @torch.no_grad()
    def set_session_local_channel_anchor(
        self,
        feature_mean: Tensor,
        feature_scale: Tensor,
        coefficient: Tensor,
        intercept: Tensor,
        fusion_cap: float,
        uncertainty_power: float = 1.0,
    ) -> None:
        expected = self.channels * 2 * self.bands
        if feature_mean.shape != (expected,) or feature_scale.shape != (expected,):
            raise ValueError("session-local channel scale contract mismatch")
        if coefficient.shape != (self.classes, expected):
            raise ValueError("session-local channel coefficient contract mismatch")
        if intercept.shape != (self.classes,):
            raise ValueError("session-local channel intercept contract mismatch")
        if not math.isfinite(float(fusion_cap)) or not 0.0 < float(fusion_cap) <= 1.0:
            raise ValueError("session-local fusion cap must be in (0,1]")
        if not math.isfinite(float(uncertainty_power)) or float(uncertainty_power) <= 0.0:
            raise ValueError("session-local uncertainty power must be finite and positive")
        self.session_local_feature_mean.copy_(feature_mean)
        self.session_local_feature_scale.copy_(feature_scale.clamp_min(1e-6))
        self.session_local_channel_anchor.weight.copy_(coefficient)
        self.session_local_channel_anchor.bias.copy_(intercept)
        self.session_local_fusion_cap.fill_(float(fusion_cap))
        self.session_local_uncertainty_power.fill_(float(uncertainty_power))
        self.session_local_anchor_enabled.fill_(True)

    def _candidate_tokens(
        self, channel: Tensor, region: Tensor, relation: Tensor
    ) -> Tensor:
        types = torch.cat([
            torch.full((self.regions,), REGION, device=channel.device),
            torch.full((self.channels,), CHANNEL, device=channel.device),
            torch.full((self.relation_count,), RELATION, device=channel.device),
        ]).long()
        tokens = torch.cat([region, channel, relation], dim=1)
        return tokens + self.type_embedding(types)[None]

    def _candidate_mask(
        self,
        opened_regions: Tensor,
        used_channels: Tensor,
        used_relations: Tensor,
        alive: Tensor,
        variant: str,
        allow_stop: bool,
    ) -> Tensor:
        batch = opened_regions.shape[0]
        region_legal = ~opened_regions
        channel_legal = opened_regions[:, self.channel_region] & ~used_channels
        relation_legal = (
            opened_regions[:, self.region_pairs[:, 0]]
            & opened_regions[:, self.region_pairs[:, 1]]
            & ~used_relations
        )
        if not bool(VARIANT_REGISTRY[variant]["graph_legality"]):
            # Keep the same targets, experts, duplicate masks, action-type
            # schedule, and budget.  Only remove the requirement that a
            # channel belongs to an opened region or that relation endpoints
            # have already been opened.
            channel_legal = ~used_channels
            relation_legal = ~used_relations
        if variant == "region_only":
            channel_legal.zero_()
            relation_legal.zero_()
        elif variant == "channel_only":
            # Channel-only removes the hierarchical prerequisite for this kill
            # baseline; all channels are immediately legal.
            region_legal.zero_()
            channel_legal = ~used_channels
            relation_legal.zero_()
        elif variant == "region_channel" or variant == "no_relation":
            relation_legal.zero_()
        stop_legal = torch.full(
            (batch, 1), bool(allow_stop), dtype=torch.bool,
            device=opened_regions.device,
        )
        mask = torch.cat([
            region_legal, channel_legal, relation_legal, stop_legal
        ], dim=1)
        return mask & alive[:, None]

    def _score_candidates(
        self,
        tokens: Tensor,
        state: Tensor,
        mask: Tensor,
        relation_score_mode: str = "state_conditioned",
    ) -> Tensor:
        if relation_score_mode not in {"state_conditioned", "fold_fixed"}:
            raise ValueError(f"unknown relation score mode {relation_score_mode}")
        query = self.policy_query(state).unsqueeze(1)
        scores = (self.candidate_key(tokens) * query).sum(dim=-1) / math.sqrt(self.width)
        scores = scores + self.candidate_prior(tokens).squeeze(-1)
        scores[:, :self.regions] += self.operation_bias[REGION]
        scores[:, self.regions:self.regions + self.channels] += self.operation_bias[CHANNEL]
        scores[:, self.regions + self.channels:] += self.operation_bias[RELATION]
        if relation_score_mode == "fold_fixed":
            relation_start = self.regions + self.channels
            scores[:, relation_start:] = (
                self.fixed_candidate_score[relation_start:self.stop_index][None]
                + self.operation_bias[RELATION]
            )
        stop = self.stop_head(state)
        scores = torch.cat([scores, stop], dim=1)
        return scores.masked_fill(~mask, -1e9)

    @staticmethod
    def _uniform_legal(mask: Tensor) -> Tensor:
        probability = mask.float()
        probability = probability / probability.sum(dim=1, keepdim=True).clamp_min(1.0)
        return torch.multinomial(probability, 1).squeeze(1)

    def _warmup_choice(self, mask: Tensor, step: int, variant: str) -> Tensor:
        if variant == "channel_only":
            target_type = CHANNEL
        elif variant == "region_only":
            target_type = REGION
        else:
            grammar = [REGION, CHANNEL, REGION, CHANNEL, RELATION, CHANNEL]
            target_type = grammar[min(step, len(grammar) - 1)]
        type_mask = torch.zeros_like(mask)
        if target_type == REGION:
            type_mask[:, :self.regions] = True
        elif target_type == CHANNEL:
            type_mask[:, self.regions:self.regions + self.channels] = True
        else:
            type_mask[:, self.regions + self.channels:-1] = True
        preferred = mask & type_mask
        fallback = ~preferred.any(dim=1)
        preferred[fallback] = mask[fallback]
        return self._uniform_legal(preferred)

    def _action_type(self, action: Tensor) -> Tensor:
        result = torch.full_like(action, STOP)
        result[action < self.regions] = REGION
        result[(action >= self.regions) & (action < self.regions + self.channels)] = CHANNEL
        result[(action >= self.regions + self.channels) & (action < self.stop_index)] = RELATION
        return result

    def _region_statistics(self, x: Tensor, region_index: Tensor) -> Tensor:
        weights = self.region_membership[region_index].to(dtype=x.dtype)
        count = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = torch.einsum("bc,bctf->btf", weights, x) / count[:, None]
        centered = x - mean[:, None]
        variance = torch.einsum("bc,bctf->btf", weights, centered.square()) / count[:, None]
        maximum = x.masked_fill(~weights.bool()[:, :, None, None], -torch.inf).amax(dim=1)
        center = torch.einsum(
            "bc,cd->bd", weights,
            self.channel_coordinates.to(device=x.device, dtype=x.dtype),
        ) / count
        return torch.cat([mean.flatten(1), variance.sqrt().flatten(1), maximum.flatten(1), center], dim=1)

    def _selected_evidence(self, x: Tensor, action: Tensor, action_type: Tensor) -> tuple[Tensor, int, int, int]:
        evidence = x.new_zeros(x.shape[0], self.width)
        region_calls = channel_calls = relation_calls = 0
        region_mask = action_type == REGION
        if region_mask.any():
            index = action[region_mask]
            evidence[region_mask] = self.region_expert(
                self._region_statistics(x[region_mask], index)
            )
            region_calls = int(region_mask.sum().item())
        channel_mask = action_type == CHANNEL
        if channel_mask.any():
            index = action[channel_mask] - self.regions
            coordinates = self.channel_coordinates.to(device=x.device, dtype=x.dtype)[index]
            values = x[channel_mask, index]
            evidence[channel_mask] = self.channel_expert(values, coordinates)
            channel_calls = int(channel_mask.sum().item())
        relation_mask = action_type == RELATION
        if relation_mask.any():
            index = action[relation_mask] - self.regions - self.channels
            pair = self.region_pairs[index]
            left = self._region_statistics(x[relation_mask], pair[:, 0])
            right = self._region_statistics(x[relation_mask], pair[:, 1])
            # Relation inputs use region mean signatures and centers only.
            cell_count = self.time * self.bands
            left_mean, left_center = left[:, :cell_count], left[:, -3:]
            right_mean, right_center = right[:, :cell_count], right[:, -3:]
            left_sequence = left_mean.reshape(-1, self.time, self.bands)
            right_sequence = right_mean.reshape(-1, self.time, self.bands)

            relation_signature = torch.cat([
                self._correlation(left_sequence, right_sequence),
                self._correlation(left_sequence[:, :-1], right_sequence[:, 1:]),
                self._correlation(right_sequence[:, :-1], left_sequence[:, 1:]),
            ], dim=1)
            features = torch.cat([
                left_mean, right_mean, left_mean * right_mean,
                (left_mean - right_mean).abs(), left_center, right_center,
                relation_signature,
            ], dim=1)
            evidence[relation_mask] = self.relation_expert(features)
            relation_calls = int(relation_mask.sum().item())
        active = action_type < STOP
        if active.any():
            evidence[active] = evidence[active] + self.evidence_type(action_type[active])
        return evidence, region_calls, channel_calls, relation_calls

    def _update_state(self, state: Tensor, evidence: Tensor, active: Tensor) -> Tensor:
        candidate = self.state_cell(evidence, state)
        gate = torch.sigmoid(self.evidence_gate(torch.cat([state, evidence], dim=1)))
        # A bounded residual preserves the calibrated cheap overview.  The
        # initial implementation normalized the whole state after each action,
        # which erased useful cross-session evidence even when an action was weak.
        updated = state + gate * torch.tanh(candidate - state)
        return torch.where(active[:, None], updated, state)

    def _evidence_logit_delta(
        self, state: Tensor, evidence: Tensor, action_type: Tensor, active: Tensor
    ) -> Tensor:
        gate = torch.sigmoid(self.evidence_gate(torch.cat([state, evidence], dim=1)))
        safe_type = action_type.clamp_max(RELATION)
        gain = F.softplus(self.evidence_logit_gain[safe_type]).unsqueeze(1)
        delta = gain * gate * self.evidence_classifier(evidence)
        return torch.where(active[:, None], delta, torch.zeros_like(delta))

    def _teacher(
        self, x: Tensor, initial: Tensor, channel_token: Tensor, region_token: Tensor
    ) -> tuple[Tensor, int, int]:
        batch = x.shape[0]
        coordinates = self.channel_coordinates.to(device=x.device, dtype=x.dtype)
        channel_evidence = self.channel_expert(
            x.reshape(batch * self.channels, self.time, self.bands),
            coordinates[None].expand(batch, -1, -1).reshape(
                batch * self.channels, 3
            ),
        ).reshape(batch, self.channels, self.width)
        channel_score = self.teacher_channel_score(torch.cat([
            channel_token, channel_evidence
        ], dim=-1)).squeeze(-1)
        channel_weight = torch.softmax(channel_score, dim=1)
        channel_summary = torch.einsum(
            "bc,bcd->bd", channel_weight, channel_evidence
        )

        region_indices = torch.arange(self.regions, device=x.device)
        expanded_x = x[:, None].expand(-1, self.regions, -1, -1, -1)
        region_input = self._region_statistics(
            expanded_x.reshape(batch * self.regions, self.channels, self.time, self.bands),
            region_indices[None].expand(batch, -1).reshape(-1),
        )
        region_evidence = self.region_expert(region_input).reshape(
            batch, self.regions, self.width
        )
        region_score = self.teacher_region_score(torch.cat([
            region_token, region_evidence
        ], dim=-1)).squeeze(-1)
        region_weight = torch.softmax(region_score, dim=1)
        region_summary = torch.einsum("br,brd->bd", region_weight, region_evidence)
        teacher_state = self.teacher_fusion(torch.cat([
            initial, channel_summary, region_summary
        ], dim=1))
        return self.classifier(teacher_state), batch * self.regions, batch * self.channels

    def _all_relation_evidence(self, x: Tensor) -> Tensor:
        """Evaluate all 28 region-pair experts for the dense matched control."""
        membership = self.region_membership.to(device=x.device, dtype=x.dtype)
        membership = membership / membership.sum(dim=1, keepdim=True).clamp_min(1.0)
        region_mean = torch.einsum("rc,bctf->brtf", membership, x)
        centers = torch.einsum(
            "rc,cd->rd", membership,
            self.channel_coordinates.to(device=x.device, dtype=x.dtype),
        )
        left_index = self.region_pairs[:, 0]
        right_index = self.region_pairs[:, 1]
        left = region_mean[:, left_index]
        right = region_mean[:, right_index]
        batch, relations = left.shape[:2]
        left_flat = left.reshape(batch * relations, self.time, self.bands)
        right_flat = right.reshape(batch * relations, self.time, self.bands)
        signature = torch.cat([
            self._correlation(left_flat, right_flat),
            self._correlation(left_flat[:, :-1], right_flat[:, 1:]),
            self._correlation(right_flat[:, :-1], left_flat[:, 1:]),
        ], dim=1)
        left_center = centers[left_index][None].expand(batch, -1, -1)
        right_center = centers[right_index][None].expand(batch, -1, -1)
        features = torch.cat([
            left.flatten(2), right.flatten(2), (left * right).flatten(2),
            (left - right).abs().flatten(2), left_center, right_center,
            signature.reshape(batch, relations, -1),
        ], dim=2)
        evidence = self.relation_expert(
            features.reshape(batch * relations, -1)
        ).reshape(batch, relations, self.width)
        relation_type = torch.full(
            (batch, relations), RELATION, dtype=torch.long, device=x.device
        )
        return evidence + self.evidence_type(relation_type)

    def forward(
        self,
        x: Tensor,
        variant: str = "adaptive",
        stochastic: bool = False,
        warmup: bool = False,
        include_teacher: bool = False,
        forced_budget: Optional[int] = None,
        minimum_actions: int = 0,
        stop_bias_offset: float = 0.0,
        channel_coordinates: Optional[Tensor] = None,
    ) -> AdaptiveOutput:
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown AdaRelate variant {variant}")
        contract = VARIANT_REGISTRY[variant]
        if x.shape[1:] != (self.channels, self.time, self.bands):
            raise ValueError("AdaRelate input must be [B,62,10,5]")
        if variant == "overview":
            forced_budget = 0
        budget = self.max_actions if forced_budget is None else int(forced_budget)
        if not 0 <= budget <= self.max_actions:
            raise ValueError("forced budget is outside [0,max_actions]")
        coordinates = self.channel_coordinates if channel_coordinates is None else channel_coordinates
        coordinates = coordinates.to(device=x.device, dtype=x.dtype)
        channel, region, relation, moments = self._cheap_tokens(x, coordinates)
        initial = self._initial_state(
            channel, moments, quality_mode=str(contract["quality_mode"])
        )
        state = initial.state
        candidate_tokens = self._candidate_tokens(channel, region, relation)
        candidate_class_logits = self.evidence_classifier(candidate_tokens)
        anchor_logits = self._base_anchor_logits(
            x, channel, region, anchor_mode=str(contract["anchor_mode"])
        )
        dynamic_residual = (
            F.softplus(self.overview_logit_gain) * self.classifier(state)
        )
        prefix = [self._compose_anchor_residual(
            anchor_logits, dynamic_residual
        )]

        teacher_logits = None
        teacher_region_calls = teacher_channel_calls = 0
        include_teacher = bool(include_teacher and contract["teacher_enabled"])
        if include_teacher:
            if not self.training:
                raise RuntimeError("the dense teacher is training-only")
            teacher_residual, teacher_region_calls, teacher_channel_calls = self._teacher(
                x, state, channel, region
            )
            teacher_logits = self._compose_anchor_residual(
                anchor_logits,
                F.softplus(self.teacher_logit_gain) * teacher_residual,
            )

        if variant == "dense_relations":
            batch = x.shape[0]
            dense_evidence = self._all_relation_evidence(x).mean(dim=1)
            active = torch.ones(batch, dtype=torch.bool, device=x.device)
            dense_delta = self._evidence_logit_delta(
                state, dense_evidence,
                torch.full((batch,), RELATION, dtype=torch.long, device=x.device),
                active,
            )
            dense_state = self._update_state(state, dense_evidence, active)
            dense_logits = self._compose_anchor_residual(
                anchor_logits, dynamic_residual + dense_delta
            )
            prefix.extend([dense_logits] * self.max_actions)
            stop_actions = torch.full(
                (batch, self.max_actions), self.stop_index,
                dtype=torch.long, device=x.device,
            )
            stop_types = torch.full_like(stop_actions, STOP)
            inactive = torch.zeros(
                batch, self.max_actions, dtype=torch.bool, device=x.device
            )
            candidate_shape = (
                batch, self.max_actions, self.candidate_count
            )
            return AdaptiveOutput(
                prefix_logits=torch.stack(prefix, dim=1),
                actions=stop_actions,
                action_types=stop_types,
                action_masks=inactive,
                candidate_logits=x.new_zeros(candidate_shape),
                candidate_masks=torch.zeros(
                    candidate_shape, dtype=torch.bool, device=x.device
                ),
                candidate_class_logits=candidate_class_logits,
                log_probs=x.new_zeros(batch, self.max_actions),
                entropies=x.new_zeros(batch, self.max_actions),
                values=self.value_head(dense_state).expand(-1, self.max_actions),
                costs=x.new_zeros(batch, self.max_actions),
                teacher_logits=teacher_logits,
                region_expert_calls=0,
                channel_expert_calls=0,
                relation_expert_calls=batch * self.relation_count,
                teacher_region_calls=teacher_region_calls,
                teacher_channel_calls=teacher_channel_calls,
                initial_channel_weights=initial.channel_weights,
                initial_learned_quality=initial.learned_quality,
                initial_robust_quality=initial.robust_quality,
                initial_stable_modulation=initial.stable_modulation,
                anchor_logits=anchor_logits,
            )

        batch = x.shape[0]
        opened_regions = torch.zeros(batch, self.regions, dtype=torch.bool, device=x.device)
        used_channels = torch.zeros(batch, self.channels, dtype=torch.bool, device=x.device)
        used_relations = torch.zeros(batch, self.relation_count, dtype=torch.bool, device=x.device)
        alive = torch.ones(batch, dtype=torch.bool, device=x.device)
        actions = []
        action_types = []
        action_masks = []
        candidate_logits = []
        candidate_masks = []
        log_probs = []
        entropies = []
        values = []
        costs = []
        region_calls = channel_calls = relation_calls = 0
        cost_by_type = x.new_tensor([1.0, 0.55, 1.25, 0.0])
        fixed_one_shot_logits = None
        if variant == "one_shot_topk":
            all_candidates = torch.ones(
                batch, self.candidate_count, dtype=torch.bool, device=x.device
            )
            fixed_one_shot_logits = self._score_candidates(
                candidate_tokens, state, all_candidates,
                relation_score_mode=str(contract["relation_score_mode"]),
            )

        for step in range(self.max_actions):
            action_masks.append(alive.clone())
            values.append(self.value_head(state).squeeze(-1))
            allow_stop = step >= minimum_actions and forced_budget is None
            mask = self._candidate_mask(
                opened_regions, used_channels, used_relations, alive,
                variant, allow_stop=allow_stop,
            )
            # AdaptiveNN-style hierarchy is structural, while the target within
            # each operation remains sample-specific.  This prevents a cheap
            # controller prior from spending the full budget repeatedly inside
            # the first region before it has compared another region.
            if bool(contract["native_hierarchy"]):
                keep = torch.zeros_like(mask)
                keep[:, self.stop_index] = mask[:, self.stop_index]
                if step == 0:
                    keep[:, :self.regions] = mask[:, :self.regions]
                    mask = keep
                elif step == 1:
                    keep[:, self.regions:self.regions + self.channels] = mask[
                        :, self.regions:self.regions + self.channels
                    ]
                    mask = keep
                elif step == 2:
                    needs_second = opened_regions.sum(dim=1) < 2
                    keep[:, :self.regions] = mask[:, :self.regions]
                    mask[needs_second] = keep[needs_second]
            if (
                forced_budget is not None and step == budget - 1
                and bool(contract["force_relation_at_budget"])
            ):
                needs_relation = ~used_relations.any(dim=1)
                relation_only = torch.zeros_like(mask)
                relation_only[:, self.regions + self.channels:-1] = mask[
                    :, self.regions + self.channels:-1
                ]
                legal_relation = relation_only.any(dim=1)
                force = needs_relation & legal_relation
                mask[force] = relation_only[force]
            if step >= budget:
                mask.zero_()
                mask[:, self.stop_index] = alive
            if not mask.any(dim=1).all():
                # Exhausted kill baselines stop even when minimum_actions was larger.
                exhausted = ~mask.any(dim=1)
                mask[exhausted, self.stop_index] = True
            if variant == "one_shot_topk":
                logits = fixed_one_shot_logits.masked_fill(~mask, -1e9)
            elif variant == "fixed_graph":
                logits = self.fixed_candidate_score[None].expand(batch, -1)
                logits = logits.masked_fill(~mask, -1e9)
            else:
                logits = self._score_candidates(
                    candidate_tokens, state, mask,
                    relation_score_mode=str(contract["relation_score_mode"]),
                )
            logits[:, self.stop_index] += stop_bias_offset
            distribution = torch.distributions.Categorical(logits=logits)
            if step >= budget:
                action = torch.full(
                    (batch,), self.stop_index, dtype=torch.long, device=x.device
                )
            elif warmup and variant != "fixed_graph":
                action = self._warmup_choice(mask, step, variant)
            elif stochastic and variant != "fixed_graph":
                action = distribution.sample()
            else:
                action = logits.argmax(dim=1)
            action = torch.where(
                alive, action,
                torch.full_like(action, self.stop_index),
            )
            action_type = self._action_type(action)
            active_acquisition = alive & (action_type < STOP)
            evidence, rc, cc, xc = self._selected_evidence(
                x, action, action_type
            )
            region_calls += rc
            channel_calls += cc
            relation_calls += xc
            logit_delta = self._evidence_logit_delta(
                state, evidence, action_type, active_acquisition
            )
            state = self._update_state(state, evidence, active_acquisition)
            dynamic_residual = dynamic_residual + logit_delta
            prefix.append(self._compose_anchor_residual(
                anchor_logits, dynamic_residual
            ))

            batch_index = torch.arange(batch, device=x.device)
            selected_region = active_acquisition & (action_type == REGION)
            if selected_region.any():
                opened_regions[batch_index[selected_region], action[selected_region]] = True
            selected_channel = active_acquisition & (action_type == CHANNEL)
            if selected_channel.any():
                channel_index = action[selected_channel] - self.regions
                used_channels[batch_index[selected_channel], channel_index] = True
            selected_relation = active_acquisition & (action_type == RELATION)
            if selected_relation.any():
                relation_index = action[selected_relation] - self.regions - self.channels
                used_relations[batch_index[selected_relation], relation_index] = True

            actions.append(action)
            action_types.append(action_type)
            candidate_logits.append(logits)
            candidate_masks.append(mask)
            log_probs.append(torch.where(
                alive, distribution.log_prob(action), torch.zeros_like(state[:, 0])
            ))
            entropies.append(torch.where(
                alive, distribution.entropy(), torch.zeros_like(state[:, 0])
            ))
            costs.append(cost_by_type[action_type])
            alive = alive & (action_type != STOP) & (step + 1 < budget)

        return AdaptiveOutput(
            prefix_logits=torch.stack(prefix, dim=1),
            actions=torch.stack(actions, dim=1),
            action_types=torch.stack(action_types, dim=1),
            action_masks=torch.stack(action_masks, dim=1),
            candidate_logits=torch.stack(candidate_logits, dim=1),
            candidate_masks=torch.stack(candidate_masks, dim=1),
            candidate_class_logits=candidate_class_logits,
            log_probs=torch.stack(log_probs, dim=1),
            entropies=torch.stack(entropies, dim=1),
            values=torch.stack(values, dim=1),
            costs=torch.stack(costs, dim=1),
            teacher_logits=teacher_logits,
            region_expert_calls=region_calls,
            channel_expert_calls=channel_calls,
            relation_expert_calls=relation_calls,
            teacher_region_calls=teacher_region_calls,
            teacher_channel_calls=teacher_channel_calls,
            initial_channel_weights=initial.channel_weights,
            initial_learned_quality=initial.learned_quality,
            initial_robust_quality=initial.robust_quality,
            initial_stable_modulation=initial.stable_modulation,
            anchor_logits=anchor_logits,
        )

    def forward_with_forced_actions(
        self,
        x: Tensor,
        forced_actions: Tensor,
        variant: str = "adaptive",
        minimum_actions: int = 0,
        zero_evidence_mask: Optional[Tensor] = None,
        channel_coordinates: Optional[Tensor] = None,
    ) -> AdaptiveOutput:
        """Replay an explicit legal trajectory without changing model parameters."""
        if variant not in self.VARIANTS:
            raise ValueError(f"forced replay does not support variant {variant}")
        contract = VARIANT_REGISTRY[variant]
        if bool(contract["dense_relation_control"]):
            raise ValueError(f"forced replay does not support variant {variant}")
        if forced_actions.shape != (x.shape[0], self.max_actions):
            raise ValueError("forced_actions must have shape [B,max_actions]")
        if zero_evidence_mask is None:
            zero_evidence_mask = torch.zeros_like(forced_actions, dtype=torch.bool)
        if zero_evidence_mask.shape != forced_actions.shape:
            raise ValueError("zero_evidence_mask must match forced_actions")
        forced_actions = forced_actions.to(device=x.device, dtype=torch.long)
        zero_evidence_mask = zero_evidence_mask.to(device=x.device, dtype=torch.bool)
        coordinates = self.channel_coordinates if channel_coordinates is None else channel_coordinates
        coordinates = coordinates.to(device=x.device, dtype=x.dtype)
        channel, region, relation, moments = self._cheap_tokens(x, coordinates)
        initial = self._initial_state(
            channel, moments, quality_mode=str(contract["quality_mode"])
        )
        state = initial.state
        candidate_tokens = self._candidate_tokens(channel, region, relation)
        candidate_class_logits = self.evidence_classifier(candidate_tokens)
        anchor_logits = self._base_anchor_logits(
            x, channel, region, anchor_mode=str(contract["anchor_mode"])
        )
        dynamic_residual = F.softplus(self.overview_logit_gain) * self.classifier(state)
        prefix = [self._compose_anchor_residual(anchor_logits, dynamic_residual)]
        batch = x.shape[0]
        opened_regions = torch.zeros(
            batch, self.regions, dtype=torch.bool, device=x.device
        )
        used_channels = torch.zeros(
            batch, self.channels, dtype=torch.bool, device=x.device
        )
        used_relations = torch.zeros(
            batch, self.relation_count, dtype=torch.bool, device=x.device
        )
        alive = torch.ones(batch, dtype=torch.bool, device=x.device)
        action_types = []
        action_masks = []
        candidate_logits = []
        candidate_masks = []
        log_probs = []
        entropies = []
        values = []
        costs = []
        region_calls = channel_calls = relation_calls = 0
        cost_by_type = x.new_tensor([1.0, 0.55, 1.25, 0.0])
        batch_index = torch.arange(batch, device=x.device)
        for step in range(self.max_actions):
            action_masks.append(alive.clone())
            values.append(self.value_head(state).squeeze(-1))
            mask = self._candidate_mask(
                opened_regions, used_channels, used_relations, alive,
                variant, allow_stop=step >= minimum_actions,
            )
            if bool(contract["native_hierarchy"]):
                keep = torch.zeros_like(mask)
                keep[:, self.stop_index] = mask[:, self.stop_index]
                if step == 0:
                    keep[:, :self.regions] = mask[:, :self.regions]
                    mask = keep
                elif step == 1:
                    keep[:, self.regions:self.regions + self.channels] = mask[
                        :, self.regions:self.regions + self.channels
                    ]
                    mask = keep
                elif step == 2:
                    needs_second = opened_regions.sum(dim=1) < 2
                    keep[:, :self.regions] = mask[:, :self.regions]
                    mask[needs_second] = keep[needs_second]
            logits = self._score_candidates(
                candidate_tokens, state, mask,
                relation_score_mode=str(contract["relation_score_mode"]),
            )
            distribution = torch.distributions.Categorical(logits=logits)
            action = torch.where(
                alive, forced_actions[:, step],
                torch.full((batch,), self.stop_index, dtype=torch.long, device=x.device),
            )
            if torch.any((action < 0) | (action > self.stop_index)):
                raise ValueError("forced action index is outside the candidate space")
            legal = mask[batch_index, action]
            if torch.any(alive & ~legal):
                raise ValueError(f"forced trajectory contains an illegal step at {step}")
            action_type = self._action_type(action)
            active_acquisition = alive & (action_type < STOP)
            evidence, rc, cc, xc = self._selected_evidence(x, action, action_type)
            evidence = torch.where(
                zero_evidence_mask[:, step, None], torch.zeros_like(evidence), evidence
            )
            region_calls += rc
            channel_calls += cc
            relation_calls += xc
            dynamic_residual = dynamic_residual + self._evidence_logit_delta(
                state, evidence, action_type, active_acquisition
            )
            state = self._update_state(state, evidence, active_acquisition)
            prefix.append(self._compose_anchor_residual(anchor_logits, dynamic_residual))
            selected_region = active_acquisition & (action_type == REGION)
            if selected_region.any():
                opened_regions[batch_index[selected_region], action[selected_region]] = True
            selected_channel = active_acquisition & (action_type == CHANNEL)
            if selected_channel.any():
                index = action[selected_channel] - self.regions
                used_channels[batch_index[selected_channel], index] = True
            selected_relation = active_acquisition & (action_type == RELATION)
            if selected_relation.any():
                index = action[selected_relation] - self.regions - self.channels
                used_relations[batch_index[selected_relation], index] = True
            action_types.append(action_type)
            candidate_logits.append(logits)
            candidate_masks.append(mask)
            log_probs.append(torch.where(
                alive, distribution.log_prob(action), torch.zeros_like(state[:, 0])
            ))
            entropies.append(torch.where(
                alive, distribution.entropy(), torch.zeros_like(state[:, 0])
            ))
            costs.append(cost_by_type[action_type])
            alive = alive & (action_type != STOP)
        return AdaptiveOutput(
            prefix_logits=torch.stack(prefix, dim=1),
            actions=forced_actions,
            action_types=torch.stack(action_types, dim=1),
            action_masks=torch.stack(action_masks, dim=1),
            candidate_logits=torch.stack(candidate_logits, dim=1),
            candidate_masks=torch.stack(candidate_masks, dim=1),
            candidate_class_logits=candidate_class_logits,
            log_probs=torch.stack(log_probs, dim=1),
            entropies=torch.stack(entropies, dim=1),
            values=torch.stack(values, dim=1),
            costs=torch.stack(costs, dim=1),
            teacher_logits=None,
            region_expert_calls=region_calls,
            channel_expert_calls=channel_calls,
            relation_expert_calls=relation_calls,
            teacher_region_calls=0,
            teacher_channel_calls=0,
            initial_channel_weights=initial.channel_weights,
            initial_learned_quality=initial.learned_quality,
            initial_robust_quality=initial.robust_quality,
            initial_stable_modulation=initial.stable_modulation,
            anchor_logits=anchor_logits,
        )

    def replay_with_target_replacement(
        self,
        x: Tensor,
        original_actions: Tensor,
        original_action_types: Tensor,
        original_index: Tensor,
        replay_seed: int,
        mode: str = "same_type_random",
        minimum_actions: int = 0,
    ) -> tuple[AdaptiveOutput, Tensor, Tensor]:
        """Build a deterministic legal same-type replacement trajectory and replay it."""
        if mode not in {"same_type_random", "unselected_same_type"}:
            raise ValueError(f"unknown replacement mode {mode}")
        if original_actions.shape != original_action_types.shape:
            raise ValueError("original action ids/types must have matching shapes")
        batch = x.shape[0]
        if original_actions.shape != (batch, self.max_actions):
            raise ValueError("original trajectory has the wrong shape")
        original_actions_cpu = original_actions.detach().cpu().long()
        original_types_cpu = original_action_types.detach().cpu().long()
        original_index_cpu = original_index.detach().cpu().long()
        replacement = torch.full_like(original_actions_cpu, self.stop_index)
        replaceable = torch.zeros_like(original_actions_cpu, dtype=torch.bool)
        pairs = self.region_pairs.detach().cpu().tolist()
        channel_region = self.channel_region.detach().cpu().tolist()
        for row in range(batch):
            opened: set[int] = set()
            used_channels: set[int] = set()
            used_relations: set[int] = set()
            all_original = set(int(value) for value in original_actions_cpu[row].tolist())
            for step in range(self.max_actions):
                action_type = int(original_types_cpu[row, step])
                if action_type == STOP:
                    replacement[row, step] = self.stop_index
                    continue
                if action_type == REGION:
                    legal = [index for index in range(self.regions) if index not in opened]
                elif action_type == CHANNEL:
                    legal = [
                        self.regions + index for index in range(self.channels)
                        if channel_region[index] in opened and index not in used_channels
                    ]
                elif action_type == RELATION:
                    legal = [
                        self.regions + self.channels + index
                        for index, (left, right) in enumerate(pairs)
                        if left in opened and right in opened and index not in used_relations
                    ]
                else:
                    raise ValueError("unknown original action type")
                if not legal:
                    raise ValueError("replacement grammar produced no legal target")
                if mode == "same_type_random":
                    excluded = {int(original_actions_cpu[row, step])}
                else:
                    excluded = all_original
                alternatives = [item for item in legal if item not in excluded]
                candidates = alternatives if alternatives else legal
                replaceable[row, step] = bool(alternatives)
                selector = (
                    int(original_index_cpu[row]) * 1_000_003
                    + int(replay_seed) * 9_176
                    + step * 131
                ) % len(candidates)
                chosen = int(candidates[selector])
                replacement[row, step] = chosen
                if action_type == REGION:
                    opened.add(chosen)
                elif action_type == CHANNEL:
                    used_channels.add(chosen - self.regions)
                else:
                    used_relations.add(chosen - self.regions - self.channels)
        replacement_device = replacement.to(x.device)
        output = self.forward_with_forced_actions(
            x, replacement_device, variant="adaptive",
            minimum_actions=minimum_actions,
        )
        return output, replacement_device, replaceable.to(x.device)


def policy_reward_tensors(
    prefix_cross_entropy: Tensor,
    costs: Tensor,
    action_mask: Tensor,
    cost_weight: float,
    reward_mode: str,
) -> tuple[Tensor, Tensor]:
    """Return classification and net rewards under one explicit credit contract."""
    if reward_mode not in {"dense_loss_drop", "terminal_loss_drop"}:
        raise ValueError(f"unknown reward mode {reward_mode}")
    mask = action_mask.to(prefix_cross_entropy.dtype)
    if prefix_cross_entropy.shape[1] != costs.shape[1] + 1:
        raise ValueError("reward tensors require one more prefix than actions")
    if costs.shape != action_mask.shape:
        raise ValueError("cost/action mask shape mismatch")
    if reward_mode == "dense_loss_drop":
        classification = (
            prefix_cross_entropy[:, :-1].detach()
            - prefix_cross_entropy[:, 1:].detach()
        )
    else:
        classification = torch.zeros_like(costs)
        valid_count = action_mask.long().sum(dim=1)
        has_action = valid_count > 0
        if has_action.any():
            row = torch.arange(costs.shape[0], device=costs.device)[has_action]
            terminal_action = valid_count[has_action] - 1
            terminal_prefix = valid_count[has_action]
            terminal_gain = (
                prefix_cross_entropy[row, 0].detach()
                - prefix_cross_entropy[row, terminal_prefix].detach()
            )
            classification[row, terminal_action] = terminal_gain
    classification = classification * mask
    net = (classification - float(cost_weight) * costs) * mask
    return classification, net


def adaptive_objective(
    output: AdaptiveOutput,
    labels: Tensor,
    class_weights: Optional[Tensor] = None,
    cost_weight: float = 0.015,
    teacher_weight: float = 0.35,
    distillation_weight: float = 0.10,
    temperature: float = 2.0,
    enable_policy: bool = True,
    enable_static_policy: bool = False,
    reward_mode: str = "dense_loss_drop",
    prefix_safety_weight: float = 0.35,
) -> tuple[Tensor, dict[str, Tensor]]:
    if not math.isfinite(float(prefix_safety_weight)) or prefix_safety_weight < 0.0:
        raise ValueError("prefix safety weight must be finite and non-negative")
    batch, prefixes, classes = output.prefix_logits.shape
    ce = F.cross_entropy(
        output.prefix_logits.reshape(batch * prefixes, classes),
        labels[:, None].expand(-1, prefixes).reshape(-1),
        weight=class_weights, reduction="none", label_smoothing=0.03,
    ).reshape(batch, prefixes)
    prefix_weight = torch.linspace(
        0.55, 1.0, prefixes, device=ce.device, dtype=ce.dtype
    )
    supervised = (ce * prefix_weight[None]).mean()
    safety = F.relu(ce[:, 1:] - ce[:, :1]).mean() if prefixes > 1 else ce.new_zeros(())
    teacher_loss = ce.new_zeros(())
    distillation = ce.new_zeros(())
    if output.teacher_logits is not None:
        teacher_loss = F.cross_entropy(
            output.teacher_logits, labels, weight=class_weights,
            label_smoothing=0.03,
        )
        target = torch.softmax(output.teacher_logits.detach() / temperature, dim=-1)
        log_probability = torch.log_softmax(output.prefix_logits / temperature, dim=-1)
        distillation = F.kl_div(
            log_probability, target[:, None].expand_as(log_probability),
            reduction="batchmean",
        ) * (temperature ** 2) / prefixes

    actor = ce.new_zeros(())
    critic = ce.new_zeros(())
    entropy = ce.new_zeros(())
    realized_gain = ce.new_zeros(())
    static_candidate = ce.new_zeros(())
    static_routing = ce.new_zeros(())
    classification_reward_mean = ce.new_zeros(())
    reward_variance = ce.new_zeros(())
    return_variance = ce.new_zeros(())
    advantage_variance = ce.new_zeros(())
    if enable_policy and output.log_probs.numel():
        mask = output.action_masks.to(ce.dtype)
        classification_reward, reward = policy_reward_tensors(
            ce, output.costs, output.action_masks, cost_weight, reward_mode
        )
        # Short horizon return provides delayed credit while the realized
        # one-step reduction retains the AdaptiveNN self-rewarding signal.
        returns = torch.zeros_like(reward)
        running = torch.zeros(batch, device=ce.device)
        for step in reversed(range(reward.shape[1])):
            running = reward[:, step] + 0.90 * running * mask[:, step]
            returns[:, step] = running
        advantage = (returns - output.values.detach()) * mask
        valid = mask.sum().clamp_min(1.0)
        actor = -(output.log_probs * advantage).sum() / valid
        critic = ((output.values - returns.detach()).square() * mask).sum() / valid
        entropy = (output.entropies * mask).sum() / valid
        realized_gain = (reward * mask).sum() / valid
        classification_reward_mean = (
            classification_reward * mask
        ).sum() / valid
        valid_reward = reward[output.action_masks]
        valid_return = returns[output.action_masks]
        valid_advantage = advantage[output.action_masks]
        reward_variance = valid_reward.var(unbiased=False)
        return_variance = valid_return.var(unbiased=False)
        advantage_variance = valid_advantage.var(unbiased=False)
    if enable_static_policy:
        candidate_count = output.candidate_class_logits.shape[1]
        candidate_ce = F.cross_entropy(
            output.candidate_class_logits.reshape(batch * candidate_count, classes),
            labels[:, None].expand(-1, candidate_count).reshape(-1),
            weight=class_weights, reduction="none", label_smoothing=0.03,
        ).reshape(batch, candidate_count)
        static_candidate = candidate_ce.mean()
        route_mask = output.candidate_masks[:, :, :candidate_count]
        active_step = output.action_masks & route_mask.any(dim=2)
        target_cost = candidate_ce[:, None].expand(-1, route_mask.shape[1], -1)
        target = target_cost.masked_fill(~route_mask, torch.inf).argmin(dim=2)
        if active_step.any():
            routing_logits = output.candidate_logits[:, :, :candidate_count]
            static_routing = F.cross_entropy(
                routing_logits[active_step], target[active_step]
            )
    total = (
        supervised + float(prefix_safety_weight) * safety
        + teacher_weight * teacher_loss
        + distillation_weight * distillation
        + 0.25 * actor + 0.10 * critic - 0.001 * entropy
        + 0.10 * static_candidate + 0.10 * static_routing
    )
    return total, {
        "loss": total.detach(), "supervised": supervised.detach(),
        "prefix_safety": safety.detach(),
        "teacher": teacher_loss.detach(), "distillation": distillation.detach(),
        "actor": actor.detach(), "critic": critic.detach(),
        "entropy": entropy.detach(), "realized_gain": realized_gain.detach(),
        "classification_reward": classification_reward_mean.detach(),
        "reward_variance": reward_variance.detach(),
        "return_variance": return_variance.detach(),
        "advantage_variance": advantage_variance.detach(),
        "prefix_safety_weight": ce.new_tensor(prefix_safety_weight).detach(),
        "static_candidate": static_candidate.detach(),
        "static_routing": static_routing.detach(),
    }
