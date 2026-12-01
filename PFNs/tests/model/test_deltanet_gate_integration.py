"""Native config/checkpoint checks plus optional CUDA execution checks.

The CPU cases instantiate the real FLA model but execute only its gate
projections. The CUDA cases exercise its recurrent kernels, cached prediction,
new-parameter-only adaptation and prediction after native checkpoint reload.
"""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch

pytest.importorskip("triton")
pytest.importorskip("fla.models")
pytest.importorskip("transformers")

from configs.fla.fla_config import get_config
from pfns.experiments.model_benchmarks.models import load_models_for_benchmark
from pfns.model.deltanet_gate import (
    deltanet_gate_position,
    install_deltanet_gates,
    new_gate_parameters,
)


VARIANTS = ("none", "position", "mlp", "mlp_position")


@pytest.fixture(scope="module")
def source_checkpoint():
    torch.manual_seed(61)
    config = get_config(
        model_type="deltanet",
        sequence_mode="Comb_ST",
        final_state_readout=True,
        deltanet_beta_decay="none",
        hidden_size=32,
        use_short_conv=False,
        use_categorical_features=False,
        config_kwargs_override={"num_hidden_layers": 2, "num_heads": 2},
    )
    model = config.model.create_model()
    return {
        "model_state_dict": model.state_dict(),
        "config": config,
    }


def _prepare_model(source_checkpoint, variant):
    config = source_checkpoint["config"]
    model = config.model.create_model()
    model.load_state_dict(source_checkpoint["model_state_dict"])
    backbone = model.transformer_layers
    install_deltanet_gates(backbone.fla, variant, hidden_size=16)
    backbone.deltanet_gate_variant = variant
    config = replace(config, model=replace(config.model, backbone=replace(
        config.model.backbone, deltanet_gate_variant=variant,
    )))
    model.requires_grad_(False)
    for parameter in new_gate_parameters(model):
        parameter.requires_grad_(True)
    return model, config


def _save_and_reload(path, model, config, device):
    torch.save({"model_state_dict": model.state_dict(), "config": config.to_dict()}, path)
    models, configs = load_models_for_benchmark(
        {"restored": {"base_path": str(path.parent), "checkpoint_name": path.name}},
        device=device,
    )
    return models["restored"], configs["restored"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_native_config_and_checkpoint_roundtrip_on_cpu(
    source_checkpoint, tmp_path, variant
):
    torch.manual_seed(62)
    model, config = _prepare_model(source_checkpoint, variant)
    assert config.model.backbone.deltanet_gate_variant == variant
    assert config.model.backbone.deltanet_gate_hidden_size == 16
    assert config.model.backbone.final_state_readout
    assert model.transformer_layers.deltanet_gate_variant == variant
    assert len(model.transformer_layers.layers) == 2
    trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert trainable == {id(parameter) for parameter in new_gate_parameters(model)}
    assert bool(trainable) == (variant != "none")
    with torch.no_grad():
        for parameter in new_gate_parameters(model):
            parameter.add_(0.01 * torch.randn_like(parameter))
    restored, restored_config = _save_and_reload(
        tmp_path / "checkpoint.pt", model, config, "cpu"
    )
    assert restored_config.to_dict() == config.to_dict()
    assert set(restored.state_dict()) == set(model.state_dict())
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], tensor, rtol=0, atol=0)
    hidden = torch.randn(2, 13, 32)
    with torch.no_grad(), deltanet_gate_position(start_position=4_000):
        for old_layer, new_layer in zip(
            model.transformer_layers.layers, restored.transformer_layers.layers
        ):
            torch.testing.assert_close(
                new_layer.attn.b_proj(hidden), old_layer.attn.b_proj(hidden),
                rtol=0, atol=0,
            )


def _predict(model, train_x, train_y, test_x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        state = model.incontext_fit(train_x, train_y)
        return model.incontext_predict(state, test_x).float()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLA execution requires CUDA/Triton.")
@pytest.mark.parametrize("variant", VARIANTS)
def test_native_cuda_forward_adaptation_and_prediction_reload(
    source_checkpoint, tmp_path, variant
):
    torch.manual_seed(63)
    model, config = _prepare_model(source_checkpoint, variant)
    original, _ = _prepare_model(source_checkpoint, "none")
    model.cuda().eval()
    original.cuda().eval()
    assert model.batch_first
    train_x = torch.randn(2, 16, 10, device="cuda")
    train_y = (torch.arange(32, device="cuda").reshape(2, 16) % 5).float()
    test_x = torch.randn(2, 4, 10, device="cuda")
    initial_prediction = _predict(model, train_x, train_y, test_x)
    torch.testing.assert_close(
        initial_prediction, _predict(original, train_x, train_y, test_x),
        rtol=3e-3, atol=3e-3,
    )
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        forward_prediction = model(x=train_x, y=train_y, test_x=test_x).float()
    torch.testing.assert_close(
        forward_prediction, initial_prediction, rtol=3e-3, atol=3e-3
    )

    frozen = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    }
    new_parameters = list(new_gate_parameters(model))
    if new_parameters:
        previous = [parameter.detach().clone() for parameter in new_parameters]
        optimizer = torch.optim.AdamW(new_parameters, lr=1e-3, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x=train_x, y=train_y, test_x=test_x)
            targets = torch.arange(8, device="cuda") % 5
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert any(parameter.grad is not None for parameter in new_parameters)
        assert all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in new_parameters
        )
        scaler.step(optimizer)
        scaler.update()
        assert any(
            not torch.equal(parameter, old)
            for parameter, old in zip(new_parameters, previous)
        )
        model.eval()
    for name, parameter in model.named_parameters():
        if name in frozen:
            torch.testing.assert_close(parameter, frozen[name], rtol=0, atol=0)
    expected = _predict(model, train_x, train_y, test_x)
    restored, _ = _save_and_reload(
        tmp_path / "checkpoint.pt", model, config, "cuda"
    )
    actual = _predict(restored, train_x, train_y, test_x)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
