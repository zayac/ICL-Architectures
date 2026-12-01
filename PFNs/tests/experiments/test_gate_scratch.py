"""Scratch initialization, matched training and checkpoint safety on CPU."""
from __future__ import annotations

from dataclasses import field, make_dataclass, replace
from pathlib import Path
import random
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn


REPO_ROOT = Path(__file__).resolve().parents[3]
RUNNER_MODULE = "workbench.experiments.gate_scratch.train"
ARM_NAMES = ("a_no_decay", "b_position", "c_mlp", "d_mlp_position", "fs_decay256")


@pytest.fixture(scope="module")
def runner():
    from workbench.experiments.gate_scratch import train

    return train


def _toy_config():
    """Keep real gate modules and Torch updates, without FLA/CUDA imports."""
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(8, 8)
            self.transformer_layers = nn.Module()
            self.transformer_layers.fla = nn.ModuleDict({
                "attention": nn.ModuleDict({"b_proj": nn.Linear(8, 2, bias=False)})})
            self.transformer_layers.deltanet_beta_decay = "none"
            self.transformer_layers.deltanet_beta_decay_t0 = 256
            self.decoder = nn.Linear(2, 1)
            self.criterion = nn.MSELoss()

        def forward(self, x):
            h = self.encoder(x)
            beta = torch.sigmoid(self.transformer_layers.fla["attention"]["b_proj"](h))
            if self.transformer_layers.deltanet_beta_decay != "none":
                t = torch.arange(x.shape[-2], device=x.device).reshape(1, -1, 1)
                c = self.transformer_layers.deltanet_beta_decay_t0
                beta = beta * c / (c + t)
            return self.decoder(beta)

    backbone_defaults = {
        "model_type": "deltanet", "final_state_readout": True, "sequence_mode": "Comb_ST",
        "deltanet_beta_decay": "none", "deltanet_beta_decay_t0": 256,
        "deltanet_beta_decay_tokens_per_step": 1, "deltanet_gate_variant": "none",
        "deltanet_gate_hidden_size": 16, "bidirectional": False,
        "state_weaving": False, "state_passing": False,
    }
    Backbone = make_dataclass("ToyBackboneConfig", [
        (name, object, field(default=value)) for name, value in backbone_defaults.items()], frozen=True)
    ModelConfig = make_dataclass("ToyModelConfig", [("backbone", object)], frozen=True,
                                namespace={"create_model": lambda self: Model()})

    def get_batch(**kwargs):
        return SimpleNamespace(x=torch.randn(2, 5, 8), single_eval_pos=None)

    def shape(self, **kwargs):
        return SimpleNamespace(single_eval_pos=3, optimizer_step_progress=1.0,
                               as_get_batch_kwargs=lambda: {})

    Shape = make_dataclass("ToyShape", [("seed", int, field(default=0)),
                                           ("max_seq_len", int, field(default=1000))], frozen=True,
                          namespace={"sample_batch_shape": shape})
    names = ("model epochs steps_per_epoch optimizer warmup_epochs min_lr scheduler "
             "validation_period test_steps_per_epoch wandb wandb_run_id num_workers "
             "debug_spike_enabled loss_jump_enabled restart_on_loss_jump batch_shape_sampler "
             "train_state_dict_save_path train_state_dict_load_path train_mixed_precision "
             "priors test_priors n_targets_per_input aggregate_k_gradients").split()

    def serialize(config):
        return {"model": {"backbone": {
                    name: getattr(config.model.backbone, name) for name in backbone_defaults}},
                "epochs": config.epochs, "steps_per_epoch": config.steps_per_epoch}

    Config = make_dataclass("ToyScratchConfig", [
        (name, object, field(default=None)) for name in names], frozen=True,
        namespace={"to_dict": serialize})
    return Config(model=ModelConfig(Backbone()), batch_shape_sampler=Shape(),
                  priors=[SimpleNamespace(create_get_batch_method=lambda: get_batch)],
                  test_priors=None, n_targets_per_input=1, train_mixed_precision=False,
                  aggregate_k_gradients=1)


def test_plan_needs_no_training_dependencies_or_checkpoint(tmp_path):
    result = subprocess.run([sys.executable, "-S", "-m", RUNNER_MODULE, "--stage", "plan",
                             "--repo", str(tmp_path)], cwd=REPO_ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "40000" in result.stdout
    assert not list(tmp_path.iterdir())


def test_defaults_match_five_arm_scratch_protocol(runner, tmp_path):
    args = runner.arguments(["--repo", str(tmp_path)])
    assert args.epochs * args.steps_per_epoch == 40000
    assert args.lr == 3e-5
    assert set(runner.ARMS) == set(ARM_NAMES)
    assert "a_frozen" not in runner.ARMS
    assert not hasattr(args, "source_checkpoint")
    repo, root = runner.resolve_paths(args)
    assert repo == tmp_path
    assert root == tmp_path / "workbench/results/gate_scratch_40000mb_seed0"


def test_build_config_has_common_original_pilot_training_settings(runner, monkeypatch):
    calls = []
    module = ModuleType("configs.fla.fla_config")

    def get_config(**kwargs):
        calls.append(kwargs)
        return _toy_config()

    module.get_config = get_config
    monkeypatch.setitem(sys.modules, module.__name__, module)
    args = runner.arguments([])
    config = runner.build_config(args)
    assert len(calls) == 1
    assert calls[0]["model_type"] == "deltanet"
    assert calls[0]["sequence_mode"] == "Comb_ST"
    assert calls[0]["final_state_readout"] is True
    assert calls[0]["hidden_size"] == 320
    assert calls[0]["config_kwargs_override"] == {"num_hidden_layers": 12, "num_heads": 4}
    assert calls[0]["batch_size"] == 8
    assert calls[0]["aggregate_k_gradients"] == 2
    assert calls[0]["max_seq_len"] == 1000
    assert calls[0]["deltanet_beta_decay"] == "none"
    assert config.epochs == 20 and config.steps_per_epoch == 2000
    assert config.optimizer.lr == 3e-5 and config.optimizer.weight_decay == 0.01
    assert config.min_lr == 2e-6 and config.warmup_epochs == 1
    assert config.validation_period == 5 and config.test_steps_per_epoch == 32
    assert config.train_state_dict_load_path is None


@pytest.mark.parametrize("location", ["repo", "ancestor", "inside_old_run"])
def test_output_cannot_overlap_repository_or_nest_in_old_experiment(runner, tmp_path, location):
    repo = tmp_path / "repo"
    repo.mkdir()
    old = repo / "exp_outputs/old"
    old.mkdir(parents=True)
    (old / "protocol.json").write_text("old experiment")
    root = {"repo": repo, "ancestor": tmp_path, "inside_old_run": old / "new"}[location]
    args = runner.arguments(["--repo", str(repo), "--output-root", str(root)])
    with pytest.raises(ValueError):
        runner.resolve_paths(args)
    assert (old / "protocol.json").read_text() == "old experiment"


def test_prepare_uses_common_fresh_random_initialization_without_loading_weights(runner, monkeypatch):
    config = _toy_config()
    args = runner.arguments(["--device", "cpu", "--seed", "9", "--mlp-hidden-size", "8"])
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("fresh initialization loaded weights"))
    inputs = torch.randn(2, 5, 8)
    prepared = {}
    for arm in ARM_NAMES:
        # Deliberately perturb the caller RNG between arms.
        torch.randn(19)
        model, arm_config, names = runner.prepare_model(config, arm, args)
        prepared[arm] = model
        assert set(names) == {name for name, _ in model.named_parameters()}
        assert all(parameter.requires_grad for parameter in model.parameters())
        expected_decay = "online_inverse" if arm == "fs_decay256" else "none"
        assert arm_config.model.backbone.deltanet_beta_decay == expected_decay
        assert model.transformer_layers.deltanet_beta_decay == expected_decay
        if arm == "fs_decay256":
            assert arm_config.model.backbone.deltanet_beta_decay_t0 == 256
            assert model.transformer_layers.deltanet_beta_decay_t0 == 256
    reference = prepared["a_no_decay"]
    for arm, model in prepared.items():
        torch.testing.assert_close(model.encoder.weight, reference.encoder.weight, atol=0, rtol=0)
        torch.testing.assert_close(model.decoder.weight, reference.decoder.weight, atol=0, rtol=0)
        if arm != "fs_decay256":
            torch.testing.assert_close(model(inputs), reference(inputs), atol=1e-6, rtol=1e-6)
    assert len({m.encoder.weight.data_ptr() for m in prepared.values()}) == 5
    assert not torch.allclose(prepared["fs_decay256"](inputs), reference(inputs), atol=1e-7, rtol=1e-7)
    assert config.model.backbone.deltanet_beta_decay == "none"
    assert config.model.backbone.deltanet_gate_variant == "none"


def test_training_seed_controls_fresh_initialization(runner):
    config = _toy_config()
    first, _, _ = runner.prepare_model(config, "a_no_decay", runner.arguments(["--seed", "11"]))
    second, _, _ = runner.prepare_model(config, "a_no_decay", runner.arguments(["--seed", "12"]))
    assert not torch.equal(first.encoder.weight, second.encoder.weight)


@pytest.mark.parametrize("arm", ARM_NAMES)
def test_every_scratch_model_can_update_backbone_and_gate(runner, arm):
    args = runner.arguments(["--device", "cpu", "--seed", "23", "--mlp-hidden-size", "8"])
    model, _, names = runner.prepare_model(_toy_config(), arm, args)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0)
    model(torch.randn(2, 5, 8)).square().mean().backward()
    optimizer.step()
    for name in ("encoder.weight", "decoder.weight"):
        assert not torch.equal(dict(model.named_parameters())[name].detach(), before[name])
    gate_names = [name for name in names if ".b_proj." in name]
    assert any(not torch.equal(dict(model.named_parameters())[name].detach(), before[name])
               for name in gate_names)
    if arm == "b_position":
        name = "transformer_layers.fla.attention.b_proj.original.weight"
        assert not torch.equal(dict(model.named_parameters())[name].detach(), before[name])


@pytest.mark.parametrize("failure", ["missing", "incomplete", "wrong_scope"])
def test_scratch_evaluation_rejects_untrained_decay_before_writing(runner, tmp_path, monkeypatch, failure):
    for suffix, attr in {"evaluation": "evaluate_models_over_seqlens",
                         "fixed_batches": "resolve_fixed_batches", "io": "save_results_bundle",
                         "models": "load_models_for_benchmark"}.items():
        module = ModuleType(f"pfns.experiments.model_benchmarks.{suffix}")
        setattr(module, attr, lambda **kwargs: pytest.fail("incomplete run reached evaluator"))
        monkeypatch.setitem(sys.modules, module.__name__, module)
    root = tmp_path / "scratch"
    for arm in ARM_NAMES:
        if arm == "fs_decay256" and failure == "missing":
            continue
        path = root / "models" / arm / "checkpoint.pt"
        path.parent.mkdir(parents=True)
        torch.save({"epoch": 1, "gate_experiment": {
            "arm": arm, "protocol_sha256": "same", "train_scope":
                "all" if arm == "fs_decay256" and failure == "wrong_scope" else "scratch",
            "trainable_parameter_names": ["weight"],
            "complete": not (arm == "fs_decay256" and failure == "incomplete")}}, path)
    args = runner.arguments(["--device", "cpu", "--eval-tasks", "1"])
    with pytest.raises((ValueError, FileNotFoundError), match="fs_decay256"):
        runner.evaluate(root, "same", args)
    assert not (root / "evaluation_seed42_tasks1").exists()


def test_scratch_evaluation_includes_new_decay_checkpoint_and_shared_tasks(runner, tmp_path, monkeypatch):
    root = tmp_path / "scratch"
    for arm in ARM_NAMES:
        path = root / "models" / arm / "checkpoint.pt"
        path.parent.mkdir(parents=True)
        torch.save({"epoch": 20, "gate_experiment": {
            "arm": arm, "protocol_sha256": "same", "train_scope": "scratch",
            "trainable_parameter_names": ["weight"], "complete": True}}, path)
    shared_batches = [object(), object()]
    models = {arm: object() for arm in ARM_NAMES}
    configs = {arm: {} for arm in ARM_NAMES}
    calls = []
    result = {"sentinel": "native results"}

    def fixed_batches(**kwargs):
        assert kwargs["experiment"]["num_repetitions"] == 2
        assert kwargs["experiment"]["seqlen_list"] == [250, 1000]
        calls.append("batches")
        return shared_batches

    def load_models(specs, *, device):
        assert tuple(specs) == ARM_NAMES
        assert len({spec["base_path"] for spec in specs.values()}) == 5
        for arm, spec in specs.items():
            assert Path(spec["base_path"]) == root / "models" / arm
            assert spec["checkpoint_name"] == "checkpoint.pt"
        calls.append("models")
        return models, configs

    def benchmark(**kwargs):
        assert kwargs["models"] is models
        assert kwargs["configs"] is configs
        assert kwargs["precomputed_batches"] is shared_batches
        assert kwargs["number_of_repetitions"] == 2
        assert kwargs["number_of_test_samples"] == 100
        assert kwargs["seqlen_list"] == [250, 1000]
        calls.append("benchmark")
        return result

    def save_results(actual, destination, **kwargs):
        assert actual is result
        assert destination.is_dir()
        calls.append("saved")

    def report(actual, destination, contexts, expected_tasks, *, arms):
        assert actual is result
        assert contexts == [250, 1000] and expected_tasks == 2
        assert tuple(arms) == ARM_NAMES
        calls.append("report")

    for suffix, attr, function in [
        ("evaluation", "evaluate_models_over_seqlens", benchmark),
        ("fixed_batches", "resolve_fixed_batches", fixed_batches),
        ("models", "load_models_for_benchmark", load_models),
        ("io", "save_results_bundle", save_results),
    ]:
        module = ModuleType(f"pfns.experiments.model_benchmarks.{suffix}")
        setattr(module, attr, function)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(runner.shared, "report_results", report)
    args = runner.arguments(["--device", "cpu", "--eval-tasks", "2", "--eval-contexts", "250,1000"])
    runner.evaluate(root, "same", args)
    assert calls == ["batches", "models", "benchmark", "saved", "report"]
    with pytest.raises(FileExistsError):
        runner.evaluate(root, "same", args)


def _training_stubs(monkeypatch):
    class OptimizerConfig:
        def create_optimizer(self, parameters):
            return torch.optim.AdamW(parameters, lr=0.01, weight_decay=0.01)

    calls, batches = [], []
    crash = {"enabled": False}

    def run_epoch(*, model, optimizer, dl, training, epoch, **kwargs):
        calls.append((training, epoch))
        if crash["enabled"] and not training and epoch == 2:
            raise RuntimeError("simulated epoch-2 interruption")
        losses = []
        for batch in dl:
            if training:
                batches.append(batch.x.clone())
            loss = model(batch.x).square().mean()
            losses.append(float(loss.detach()))
            if training:
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        return SimpleNamespace(loss=sum(losses) / len(losses), grad_norm_ema_mean=0.2,
                               grad_norm_infinite_steps_fraction=0.0)

    def scheduler(optimizer, warmup_epochs, epochs, *, min_lr):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 0.9 ** epoch)

    for name, attrs in {
        "pfns.train": {"train_or_evaluate_epoch": run_epoch},
        "pfns.utils": {"get_cosine_schedule_with_warmup": scheduler},
    }.items():
        module = ModuleType(name)
        for attr, value in attrs.items():
            setattr(module, attr, value)
        monkeypatch.setitem(sys.modules, name, module)
    return OptimizerConfig(), calls, batches, crash


def test_scratch_epoch_resume_matches_uninterrupted_training(runner, tmp_path, monkeypatch):
    optimizer, calls, _, crash = _training_stubs(monkeypatch)
    config = replace(_toy_config(), optimizer=optimizer, epochs=2, steps_per_epoch=4,
                     warmup_epochs=1, min_lr=0.0, scheduler="cosine_decay",
                     test_steps_per_epoch=2, validation_period=1)
    args = runner.arguments(["--device", "cpu", "--epochs", "2", "--steps-per-epoch", "4",
                             "--validation-batches", "2", "--seed", "19"])
    uninterrupted, interrupted = tmp_path / "full", tmp_path / "interrupted"
    runner.train_arm(uninterrupted, "b_position", config, "same-protocol", args)
    expected = torch.load(uninterrupted / "models/b_position/checkpoint.pt", weights_only=True)
    crash["enabled"] = True
    with pytest.raises(RuntimeError, match="simulated epoch-2"):
        runner.train_arm(interrupted, "b_position", config, "same-protocol", args)
    before = torch.load(interrupted / "models/b_position/checkpoint.pt", weights_only=True)
    assert before["epoch"] == 1
    assert before["gate_experiment"]["complete"] is False
    crash["enabled"] = False
    calls.clear()
    args.resume = True
    runner.train_arm(interrupted, "b_position", config, "same-protocol", args)
    path = interrupted / "models/b_position/checkpoint.pt"
    actual = torch.load(path, weights_only=True)
    assert calls == [(True, 2), (False, 2)]
    assert actual["epoch"] == 2
    assert actual["gate_experiment"]["train_scope"] == "scratch"
    assert actual["gate_experiment"]["complete"] is True
    assert actual["history"] == expected["history"]
    assert actual["scheduler_state_dict"] == expected["scheduler_state_dict"]
    for name, value in expected["model_state_dict"].items():
        torch.testing.assert_close(actual["model_state_dict"][name], value, rtol=0, atol=0)
    calls.clear()
    checkpoint_bytes = path.read_bytes()
    runner.train_arm(interrupted, "b_position", config, "same-protocol", args)
    assert not calls
    assert path.read_bytes() == checkpoint_bytes


def test_all_five_arms_train_on_identical_batches(runner, tmp_path, monkeypatch):
    optimizer, calls, batches, _ = _training_stubs(monkeypatch)
    config = replace(_toy_config(), optimizer=optimizer, epochs=1, steps_per_epoch=2,
                     warmup_epochs=1, min_lr=0.0, scheduler="cosine_decay",
                     test_steps_per_epoch=1, validation_period=1)
    args = runner.arguments(["--device", "cpu", "--epochs", "1", "--steps-per-epoch", "2",
                             "--validation-batches", "1", "--seed", "29"])
    expected = None
    for arm in ARM_NAMES:
        batches.clear()
        calls.clear()
        # Arm-specific RNG consumption cannot change the paired training data.
        random.random()
        torch.randn(23)
        runner.train_arm(tmp_path / "run", arm, config, "same-protocol", args)
        saved = torch.load(tmp_path / "run" / "models" / arm / "checkpoint.pt", weights_only=True)
        assert saved["gate_experiment"]["complete"] is True
        assert saved["gate_experiment"]["train_scope"] == "scratch"
        assert saved["gate_experiment"]["arm"] == arm
        assert saved["epoch"] == 1
        assert calls == [(True, 1), (False, 1)]
        if expected is None:
            expected = [batch.clone() for batch in batches]
        else:
            assert len(expected) == len(batches)
            for left, right in zip(expected, batches):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
    # Validate actual runner-saved files through the comparison script's real
    # provenance/config preflight, rather than a hand-written metadata fixture.
    from workbench.experiments.gate_scratch import evaluate as comparison

    eval_args = comparison.arguments(["--device", "cpu",
                                      "--gate-run", str(tmp_path / "run"),
                                      "--output-root", str(tmp_path / "comparison")])
    _, _, checkpoints = comparison.resolve_paths(eval_args)
    assert tuple(checkpoints) == ARM_NAMES
    comparison.validate_checkpoints(checkpoints)
