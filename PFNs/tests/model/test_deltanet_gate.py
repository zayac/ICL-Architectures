"""CPU contracts for checkpoint-preserving, frozen-backbone gate adaptation."""
from __future__ import annotations

import copy
import io

import pytest
import torch
from torch import nn

from pfns.model.deltanet_gate import (
    MLPDeltaNetGate,
    PositionDeltaNetGate,
    deltanet_gate_position,
    install_deltanet_gates,
    new_gate_parameters,
)


class ToyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.b_proj = nn.Linear(7, 4, bias=False)
        self.frozen_projection = nn.Linear(4, 7, bias=False)

    def forward(self, x):
        return self.frozen_projection(torch.sigmoid(self.b_proj(x)))


class ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = ToyAttention()

    def forward(self, x):
        return x + self.attn(x)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([ToyLayer(), ToyLayer()])
        self.decoder = nn.Linear(7, 3)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.decoder(x)


@pytest.mark.parametrize("variant", ["position", "mlp", "mlp_position"])
@pytest.mark.parametrize("bias", [False, True])
def test_new_gate_reproduces_original_logits_at_initialization(variant, bias):
    torch.manual_seed(13)
    original = nn.Linear(7, 4, bias=bias).double()
    x = torch.randn(3, 19, 7, dtype=torch.float64)
    expected = original(x)
    if variant == "position":
        gate = PositionDeltaNetGate(copy.deepcopy(original))
    else:
        gate = MLPDeltaNetGate(original, 16, use_position=variant == "mlp_position")
        assert not any(name.startswith("original") for name in gate.state_dict())
        assert torch.count_nonzero(gate.input.weight[8:, :7]) > 0
    with deltanet_gate_position(128_000):
        actual = gate(x)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_none_preserves_original_parameters_and_checkpoint_keys():
    model = ToyModel()
    parameters = dict(model.named_parameters())
    state = {name: value.clone() for name, value in model.state_dict().items()}
    assert install_deltanet_gates(model, "none") == []
    assert list(new_gate_parameters(model)) == []
    assert all(dict(model.named_parameters())[name] is value for name, value in parameters.items())
    assert set(model.state_dict()) == set(state)
    for name, value in state.items():
        assert torch.equal(model.state_dict()[name], value)


@pytest.mark.parametrize("variant", ["position", "mlp", "mlp_position"])
def test_only_new_gate_parameters_change_during_adaptation(variant):
    torch.manual_seed(3)
    model = ToyModel()
    x = torch.randn(2, 9, 7)
    before_outputs = model(x).detach()
    original_betas = [layer.attn.b_proj.weight.detach().clone() for layer in model.layers]
    names = install_deltanet_gates(model, variant, hidden_size=16)
    torch.testing.assert_close(model(x), before_outputs)
    model.requires_grad_(False)
    parameters = list(new_gate_parameters(model))
    for parameter in parameters:
        parameter.requires_grad_(True)
    assert set(names) == {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    optimizer = torch.optim.AdamW(parameters, lr=0.03, weight_decay=0.0)
    target = torch.randn(2, 9, 3)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x), target)
        loss.backward()
        optimizer.step()
    changed = {name for name, value in model.named_parameters() if not torch.equal(value, before[name])}
    assert changed
    assert changed <= set(names)
    for name, value in model.named_parameters():
        if name not in names:
            assert value.grad is None
            assert torch.equal(value, before[name])
    if variant == "position":
        for index, layer in enumerate(model.layers):
            assert torch.equal(layer.attn.b_proj.original.weight, original_betas[index])
    else:
        # The extra randomly initialized units acquire nonzero outgoing weights.
        assert any(torch.count_nonzero(layer.attn.b_proj.output.weight[:, 8:]) for layer in model.layers)


@pytest.mark.parametrize("variant", ["position", "mlp_position"])
def test_global_position_offsets_match_full_sequence_and_restore_nested_context(variant):
    torch.manual_seed(2)
    original = nn.Linear(7, 4, bias=False)
    if variant == "position":
        gate = PositionDeltaNetGate(original)
        with torch.no_grad():
            gate.position_weight.fill_(0.3)
    else:
        gate = MLPDeltaNetGate(original, 16, use_position=True)
        with torch.no_grad():
            gate.input.weight[:4, -1].fill_(0.2)
    x = torch.randn(2, 11, 7)
    with deltanet_gate_position(40):
        expected = gate(x)
        with deltanet_gate_position(900):
            assert not torch.allclose(gate(x), expected)
        torch.testing.assert_close(gate(x), expected)
    chunks = []
    for start, end in [(0, 3), (3, 8), (8, 11)]:
        with deltanet_gate_position(40 + start):
            chunks.append(gate(x[:, start:end]))
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected)
    assert not torch.allclose(gate(x), expected)


def test_position_counts_global_rows_and_shared_tokens_exactly():
    original = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        original.weight.zero_()
    gate = PositionDeltaNetGate(original)
    with torch.no_grad():
        gate.position_weight.fill_(1)
    x = torch.zeros(1, 4, 2)
    with deltanet_gate_position(start_position=5, tokens_per_step=2):
        logits = gate(x)
    torch.testing.assert_close(logits[0, :, 0], torch.log1p(torch.tensor([5., 5., 6., 6.])))
    with pytest.raises(RuntimeError):
        with deltanet_gate_position(99):
            raise RuntimeError("test restoration on failure")
    torch.testing.assert_close(gate(x)[0, :, 0], torch.log1p(torch.arange(4).float()))


@pytest.mark.parametrize("variant", ["position", "mlp", "mlp_position"])
def test_adapted_gate_checkpoint_loads_strictly(variant):
    torch.manual_seed(5)
    model = ToyModel()
    install_deltanet_gates(model, variant)
    with torch.no_grad():
        for parameter in new_gate_parameters(model):
            parameter.add_(torch.randn_like(parameter) * 0.02)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = ToyModel()
    install_deltanet_gates(restored, variant)
    restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
    x = torch.randn(2, 17, 7)
    with deltanet_gate_position(1_000):
        torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)


def test_invalid_installation_fails_before_modifying_any_gate():
    model = ToyModel()
    original = model.layers[0].attn.b_proj
    with pytest.raises(ValueError, match="integer >= 8"):
        install_deltanet_gates(model, "mlp", hidden_size=7)
    assert model.layers[0].attn.b_proj is original
    install_deltanet_gates(model, "position")
    with pytest.raises(ValueError, match="unmodified nn.Linear"):
        install_deltanet_gates(model, "position")
    with pytest.raises(ValueError, match="Unknown"):
        install_deltanet_gates(ToyModel(), "typo")
    with pytest.raises(ValueError, match="No DeltaNet"):
        install_deltanet_gates(nn.Linear(3, 2), "position")


@pytest.mark.parametrize("start,tokens", [(-1, 1), (0, 0), (0, 1.5), (torch.tensor([-1]), 1)])
def test_invalid_position_is_rejected(start, tokens):
    with pytest.raises(ValueError):
        with deltanet_gate_position(start, tokens):
            pass
