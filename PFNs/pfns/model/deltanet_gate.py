"""Opt-in DeltaNet beta-logit projections for frozen-checkpoint experiments.

The FLA attention layer still applies its original sigmoid. These modules only
replace ``b_proj`` and return logits. Position is the zero-based context write
index, supplied by the backbone while it runs FLA; it is not a row identifier.
This module depends only on PyTorch so the initialization and freezing contract
can be tested without CUDA or the FLA package.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Literal

import torch
from torch import nn


DeltaNetGateVariant = Literal["none", "position", "mlp", "mlp_position"]
DELTANET_GATE_VARIANTS = frozenset({"none", "position", "mlp", "mlp_position"})

# start_position counts rows, just like the existing beta-decay position API.
_POSITION: ContextVar[tuple[int | torch.Tensor, int]] = ContextVar(
    "deltanet_gate_position", default=(0, 1)
)


@contextmanager
def deltanet_gate_position(
    start_position: int | torch.Tensor = 0,
    tokens_per_step: int = 1,
) -> Iterator[None]:
    """Supply a context offset, restoring the previous offset on exit.

``tokens_per_step`` is provided for consistency with the existing position
plumbing; the experiment itself supports Combined Single-Target (one token per
row). A tensor offset is either scalar or has one value per sequence position.
"""
    if isinstance(tokens_per_step, bool) or not isinstance(tokens_per_step, int) or tokens_per_step < 1:
        raise ValueError("tokens_per_step must be a positive integer.")
    if isinstance(start_position, torch.Tensor):
        if start_position.ndim > 1 or bool((start_position < 0).any()):
            raise ValueError("start_position must be a nonnegative scalar or vector.")
    elif isinstance(start_position, bool) or not isinstance(start_position, int) or start_position < 0:
        raise ValueError("start_position must be a nonnegative integer or tensor.")
    token = _POSITION.set((start_position, tokens_per_step))
    try:
        yield
    finally:
        _POSITION.reset(token)


def _position_feature(hidden_states: torch.Tensor) -> torch.Tensor:
    """Return log(1 + global row index), with shape broadcastable to (..., S, 1)."""
    if hidden_states.ndim < 2:
        raise ValueError("Gate input must include sequence and feature dimensions.")
    length = hidden_states.shape[-2]
    start, tokens_per_step = _POSITION.get()
    positions = torch.arange(length, device=hidden_states.device, dtype=torch.long)
    positions = torch.div(positions, tokens_per_step, rounding_mode="floor").float()
    if isinstance(start, torch.Tensor):
        if start.ndim == 1 and start.numel() != length:
            raise ValueError("A vector start_position must match the sequence length.")
        start = start.to(device=hidden_states.device, dtype=torch.float32)
    positions = positions + start
    shape = [1] * hidden_states.ndim
    shape[-2] = length
    return torch.log1p(positions).reshape(shape).to(dtype=hidden_states.dtype)


class PositionDeltaNetGate(nn.Module):
    """Keep the original projection frozen and learn one position coefficient/head."""

    def __init__(self, original: nn.Linear):
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.original = original
        self.original.requires_grad_(False)
        self.position_weight = nn.Parameter(original.weight.new_zeros(self.out_features))
        self.train(original.training)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.original(hidden_states)
        position = _position_feature(hidden_states).to(dtype=logits.dtype)
        return logits + position * self.position_weight.to(dtype=logits.dtype)


class MLPDeltaNetGate(nn.Module):
    """A new MLP replacing W, initialized to the original linear function.

For H output heads, the first 2H hidden units encode ReLU(Wh+b) and
ReLU(-Wh-b); the output takes their difference. Additional hidden units have
random input weights and zero output weights, so they can learn without
changing the initial function. There is no retained linear/residual W branch.
"""

    def __init__(self, original: nn.Linear, hidden_size: int = 16, *, use_position: bool = False):
        super().__init__()
        heads = original.out_features
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 2 * heads:
            raise ValueError(f"hidden_size must be an integer >= {2 * heads} (two units per head).")
        self.in_features = original.in_features
        self.out_features = heads
        self.use_position = bool(use_position)
        factory = {"device": original.weight.device, "dtype": original.weight.dtype}
        self.input = nn.Linear(self.in_features + int(self.use_position), hidden_size, **factory)
        self.output = nn.Linear(hidden_size, heads, **factory)
        with torch.no_grad():
            self.input.bias.zero_()
            self.input.weight[:heads, :self.in_features].copy_(original.weight)
            self.input.weight[heads:2 * heads, :self.in_features].copy_(-original.weight)
            if original.bias is not None:
                self.input.bias[:heads].copy_(original.bias)
                self.input.bias[heads:2 * heads].copy_(-original.bias)
            if self.use_position:
                self.input.weight[:, -1].zero_()
            self.output.weight.zero_()
            self.output.bias.zero_()
            identity = torch.eye(heads, **factory)
            self.output.weight[:, :heads].copy_(identity)
            self.output.weight[:, heads:2 * heads].copy_(-identity)
        self.train(original.training)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_position:
            position = _position_feature(hidden_states).expand(*hidden_states.shape[:-1], 1)
            hidden_states = torch.cat((hidden_states, position), dim=-1)
        return self.output(torch.relu(self.input(hidden_states)))


def new_gate_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    """Yield only introduced parameters; exclude the original projection in B."""
    seen: set[int] = set()
    for module in model.modules():
        if isinstance(module, PositionDeltaNetGate):
            parameters = (module.position_weight,)
        elif isinstance(module, MLPDeltaNetGate):
            parameters = module.parameters()
        else:
            continue
        for parameter in parameters:
            if id(parameter) not in seen:
                seen.add(id(parameter))
                yield parameter


def install_deltanet_gates(
    fla_model: nn.Module,
    variant: DeltaNetGateVariant,
    hidden_size: int = 16,
) -> list[str]:
    """Replace every DeltaNet ``b_proj``; return introduced parameter names.

``none`` is an exact no-op with unchanged state-dict keys. The backbone checks
architecture compatibility. Repeated installation is rejected rather than
silently wrapping an existing gate. Call this after loading the original
checkpoint, or before strict loading of an adapted checkpoint's state dict.
"""
    if variant not in DELTANET_GATE_VARIANTS:
        raise ValueError(f"Unknown DeltaNet gate variant: {variant!r}.")
    if variant == "none":
        return []
    targets = [
        (name, module) for name, module in fla_model.named_modules()
        if name == "b_proj" or name.endswith(".b_proj")
    ]
    if not targets:
        raise ValueError("No DeltaNet b_proj modules were found.")
    for name, module in targets:
        if not isinstance(module, nn.Linear):
            raise ValueError(f"Expected an unmodified nn.Linear at {name}; found {type(module).__name__}.")
        if variant in {"mlp", "mlp_position"} and (
            isinstance(hidden_size, bool)
            or not isinstance(hidden_size, int)
            or hidden_size < 2 * module.out_features
        ):
            raise ValueError(f"hidden_size must be an integer >= {2 * module.out_features} for {name}.")
    for name, original in targets:
        if variant == "position":
            gate = PositionDeltaNetGate(original)
        else:
            gate = MLPDeltaNetGate(original, hidden_size, use_position=variant == "mlp_position")
        parent_name, _, child_name = name.rpartition(".")
        parent = fla_model.get_submodule(parent_name) if parent_name else fla_model
        setattr(parent, child_name, gate)
    introduced = {id(parameter) for parameter in new_gate_parameters(fla_model)}
    return [name for name, parameter in fla_model.named_parameters() if id(parameter) in introduced]
