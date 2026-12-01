#!/usr/bin/env python3
"""Train five DeltaNet gate architectures from scratch under one protocol.

The default stage prints the training plan. The evaluate and all stages
include synthetic evaluation. The companion evaluate module also runs TabArena.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import math
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

from . import _training as shared


ARMS = {
    "a_no_decay": {"gate_variant": "none", "beta_decay": "none"},
    "b_position": {"gate_variant": "position", "beta_decay": "none"},
    "c_mlp": {"gate_variant": "mlp", "beta_decay": "none"},
    "d_mlp_position": {"gate_variant": "mlp_position", "beta_decay": "none"},
    "fs_decay256": {"gate_variant": "none", "beta_decay": "online_inverse"},
}
VERSION = 1


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "train", "evaluate", "all"), default="plan")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--run-name")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--arm", choices=("all", *ARMS), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--aggregate-k-gradients", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--mlp-hidden-size", type=int, default=16)
    parser.add_argument("--validation-batches", type=int, default=32)
    parser.add_argument("--validation-period", type=int, default=5)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--eval-tasks", type=int, default=32)
    parser.add_argument("--eval-label", default="")
    parser.add_argument("--eval-contexts", type=lambda value: [int(v) for v in value.split(",")],
                        default=shared.CONTEXTS)
    args = parser.parse_args(argv)
    for name in ("epochs", "steps_per_epoch", "batch_size", "aggregate_k_gradients",
                 "mlp_hidden_size", "validation_batches", "validation_period", "eval_tasks"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.mlp_hidden_size < 8:
        parser.error("--mlp-hidden-size must be at least 8 for four heads")
    if args.steps_per_epoch % args.aggregate_k_gradients:
        parser.error("--steps-per-epoch must be divisible by --aggregate-k-gradients")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not math.isfinite(args.min_lr) or not 0 <= args.min_lr <= args.lr:
        parser.error("--min-lr must be finite and between zero and --lr")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and nonnegative")
    if not 0 <= args.warmup_epochs <= args.epochs:
        parser.error("--warmup-epochs must be between zero and --epochs")
    if args.seed < 0 or args.eval_seed < 0:
        parser.error("seeds must be nonnegative")
    if (not args.eval_contexts or min(args.eval_contexts) < 1
            or args.eval_contexts != sorted(set(args.eval_contexts))):
        parser.error("--eval-contexts must be positive, distinct and increasing")
    if args.arm != "all" and args.stage in {"evaluate", "all"}:
        parser.error("Select one arm with --stage train; evaluation compares all five arms")
    for name in ("run_name", "eval_label"):
        value = getattr(args, name)
        if value and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            parser.error(f"--{name.replace('_', '-')} must be a simple name, not a path")
    return args


def resolve_paths(args):
    repo = args.repo.expanduser().resolve()
    name = args.run_name or f"gate_scratch_{args.epochs * args.steps_per_epoch}mb_seed{args.seed}"
    root = args.output_root.expanduser() if args.output_root is not None else Path("workbench/results") / name
    root = (root if root.is_absolute() else repo / root).resolve()
    if root == repo or root in repo.parents:
        raise ValueError("Output must be a separate experiment directory")
    for parent in root.parents:
        if (parent / "protocol.json").is_file():
            raise ValueError(f"Output cannot be nested inside an existing experiment: {parent}")
    return repo, root


def build_config(args):
    """Build the original fresh-pilot recipe with common explicit settings."""
    from configs.fla.fla_config import get_config
    from pfns.optimizer import OptimizerConfig

    config = get_config(
        model_type="deltanet", sequence_mode="Comb_ST", training_setup="high",
        hidden_size=320, config_kwargs_override={"num_hidden_layers": 12, "num_heads": 4},
        final_state_readout=True, deltanet_beta_decay="none", deltanet_beta_decay_t0=256,
        deltanet_beta_decay_tokens_per_step=1, use_short_conv=False,
        batch_size=args.batch_size, aggregate_k_gradients=args.aggregate_k_gradients,
        max_seq_len=1000, steps_per_epoch=args.steps_per_epoch, lr=args.lr,
    )
    return replace(
        config, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
        optimizer=OptimizerConfig(optimizer="adamw", lr=args.lr, weight_decay=args.weight_decay),
        aggregate_k_gradients=args.aggregate_k_gradients,
        warmup_epochs=args.warmup_epochs, min_lr=args.min_lr, scheduler="cosine_decay",
        validation_period=args.validation_period, test_steps_per_epoch=args.validation_batches,
        wandb=None, wandb_run_id=None, num_workers=0,
        debug_spike_enabled=False, loss_jump_enabled=False, restart_on_loss_jump=False,
        batch_shape_sampler=replace(config.batch_shape_sampler,
                                    seed=shared.batch_seed(args.seed, "shape", 0, 0)),
        train_state_dict_save_path=None, train_state_dict_load_path=None,
    )


def prepare_model(base_config, arm, args):
    """Create independent models with identical initial shared random weights."""
    from pfns.model.deltanet_gate import install_deltanet_gates

    treatment = ARMS[arm]
    base_backbone = base_config.model.backbone
    if (base_backbone.model_type != "deltanet" or not base_backbone.final_state_readout
            or base_backbone.sequence_mode != "Comb_ST"
            or base_backbone.deltanet_beta_decay != "none"
            or getattr(base_backbone, "deltanet_gate_variant", "none") != "none"):
        raise ValueError("Scratch initialization requires the common unmodified no-decay config")
    # Construct the same ungated model first in every arm, so differing numbers
    # of MLP initialization draws cannot change the encoder/decoder/backbone.
    shared.seed_everything(args.seed)
    model = base_config.model.create_model()
    backbone = model.transformer_layers
    install_deltanet_gates(backbone.fla, treatment["gate_variant"], hidden_size=args.mlp_hidden_size)
    backbone.deltanet_gate_variant = treatment["gate_variant"]
    backbone.deltanet_gate_hidden_size = args.mlp_hidden_size
    backbone.deltanet_beta_decay = treatment["beta_decay"]
    backbone.deltanet_beta_decay_t0 = 256
    backbone.deltanet_beta_decay_tokens_per_step = 1
    config = replace(base_config, model=replace(base_config.model, backbone=replace(
        base_backbone, deltanet_gate_variant=treatment["gate_variant"],
        deltanet_gate_hidden_size=args.mlp_hidden_size,
        deltanet_beta_decay=treatment["beta_decay"], deltanet_beta_decay_t0=256,
        deltanet_beta_decay_tokens_per_step=1)))
    # PositionDeltaNetGate freezes its original projection on installation;
    # scratch training deliberately trains that projection and every other weight.
    model.requires_grad_(True)
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not names:
        raise ValueError(f"Scratch arm has no trainable parameters: {arm}")
    # Use the same subsequent stochastic training stream after different-size
    # gate initializations. Data generation additionally isolates its own RNG.
    shared.seed_everything(shared.batch_seed(args.seed, "model_training", 0, 0))
    return model, config, names


def train_arm(root, arm, base_config, digest, args):
    import torch
    from pfns.train import train_or_evaluate_epoch
    from pfns.utils import get_cosine_schedule_with_warmup

    if arm not in ARMS:
        raise ValueError(f"Unknown scratch arm: {arm}")
    path = shared.output_path(root, "models", arm, "checkpoint.pt")
    saved = None
    if path.exists():
        if not args.resume:
            raise FileExistsError(f"Checkpoint exists: {path}; use --resume")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        shared.validate_saved_checkpoint(saved, arm, digest)
        if saved["gate_experiment"]["complete"]:
            print(f"{arm}: already complete; skipping", flush=True)
            return
    model, config, names = prepare_model(base_config, arm, args)
    config = replace(config, train_state_dict_save_path=str(path), train_state_dict_load_path=None)
    path.parent.mkdir(parents=True, exist_ok=True)
    shared.atomic_json(path.parent / "trainable_parameters.json",
                       {"names": names, "count": sum(p.numel() for p in model.parameters())})
    print(f"{arm}: {sum(p.numel() for p in model.parameters()):,} trainable parameters (from scratch)", flush=True)
    model.to(args.device)
    optimizer = config.optimizer.create_optimizer(list(model.parameters()))
    updates = [0]

    def count_update(*_):
        updates[0] += 1

    optimizer.register_step_post_hook(count_update)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, args.warmup_epochs, args.epochs, min_lr=args.min_lr)
    scaler = (torch.amp.GradScaler("cuda", enabled=config.train_mixed_precision)
              if args.device.startswith("cuda") else None)
    history, previous_grad_norm, start_epoch = [], 0.0, 1
    if saved is not None:
        if names != saved["gate_experiment"]["trainable_parameter_names"]:
            raise ValueError("Trainable parameter set changed on resume")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        if scaler and saved["scaler_state_dict"] is not None:
            scaler.load_state_dict(saved["scaler_state_dict"])
        shared.restore_rng(saved["rng_state"])
        history = saved["history"]
        previous_grad_norm = saved["previous_grad_norm"]
        start_epoch = int(saved["epoch"]) + 1
        if not 1 <= start_epoch <= args.epochs:
            raise ValueError("Incomplete checkpoint has an invalid scratch epoch")
    else:
        shared.save_arm(path, model, config, optimizer, scheduler, scaler, 0, arm, digest,
                        names, history, previous_grad_norm, complete=False)
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, args.epochs + 1):
        updates[0] = 0
        result = train_or_evaluate_epoch(
            c=config, model=model, optimizer=optimizer,
            dl=shared.SeededPriorLoader(config, args.seed, epoch, args.steps_per_epoch, "train"),
            device=args.device, scaler=scaler, criterion=model.criterion,
            rank=0, using_dist=False, training=True, epoch=epoch,
            last_epoch_result=SimpleNamespace(grad_norm_ema_mean=previous_grad_norm))
        if updates[0] == 0:
            raise RuntimeError(f"No optimizer updates completed in {arm} epoch {epoch}")
        if not math.isfinite(result.loss):
            raise RuntimeError(f"Non-finite training loss in {arm}; previous checkpoint remains available")
        validation_loss = None
        if epoch == 1 or epoch == args.epochs or epoch % args.validation_period == 0:
            with torch.no_grad():
                validation = train_or_evaluate_epoch(
                    c=config, model=model, optimizer=optimizer,
                    dl=shared.SeededPriorLoader(config, args.seed, epoch, args.validation_batches, "validation"),
                    device=args.device, scaler=None, criterion=model.criterion,
                    rank=0, using_dist=False, training=False, epoch=epoch)
            validation_loss = validation.loss
            if not math.isfinite(validation_loss):
                raise RuntimeError(f"Non-finite validation loss in {arm}; previous checkpoint remains available")
        history.append({"epoch": epoch, "train_loss": result.loss, "validation_loss": validation_loss,
                        "lr": optimizer.param_groups[0]["lr"], "optimizer_updates": updates[0],
                        "nonfinite_gradient_fraction": result.grad_norm_infinite_steps_fraction})
        previous_grad_norm = result.grad_norm_ema_mean
        scheduler.step()
        shared.save_arm(path, model, config, optimizer, scheduler, scaler, epoch, arm, digest,
                        names, history, previous_grad_norm, complete=epoch == args.epochs)
        print(f"{arm} epoch {epoch}/{args.epochs}: loss={result.loss:.5f}, validation={validation_loss}", flush=True)
    del model, optimizer, scaler, saved
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate(root, digest, args):
    import torch
    from pfns.experiments.model_benchmarks.evaluation import evaluate_models_over_seqlens
    from pfns.experiments.model_benchmarks.fixed_batches import resolve_fixed_batches
    from pfns.experiments.model_benchmarks.io import save_results_bundle
    from pfns.experiments.model_benchmarks.models import load_models_for_benchmark

    destination = shared.evaluation_destination(root, args.eval_seed, args.eval_tasks, args.eval_label)
    specs, hashes = {}, {}
    for arm in ARMS:
        path = shared.output_path(root, "models", arm, "checkpoint.pt")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        shared.validate_saved_checkpoint(checkpoint, arm, digest, require_complete=True)
        if int(checkpoint.get("epoch", 0)) < 1 or not checkpoint["gate_experiment"].get("trainable_parameter_names"):
            raise ValueError(f"Scratch checkpoint was not trained: {arm}")
        del checkpoint
        specs[arm] = {"base_path": str(path.parent), "checkpoint_name": path.name}
        hashes[arm] = shared.file_sha256(path)
    experiment = {"name": "gate_scratch_comparison", "num_classes": 5, "num_features": 10,
                  "num_test_samples": 100, "num_repetitions": args.eval_tasks,
                  "data_generation_seed": args.eval_seed, "use_warmup_iters": False,
                  "print_timing": False, "seqlen_list": args.eval_contexts}
    destination.mkdir()
    shared.atomic_json(destination / "evaluation_protocol.json",
                       {"experiment": experiment, "protocol_sha256": digest, "checkpoints_sha256": hashes})
    batches = resolve_fixed_batches(experiment=experiment, output_root=root,
                                    default_device=args.device, wandb={"enabled": False})
    models, configs = load_models_for_benchmark(specs, device=args.device)
    results = evaluate_models_over_seqlens(
        models=models, configs=configs, seqlen_list=args.eval_contexts,
        num_features=10, num_classes=5, number_of_test_samples=100,
        number_of_repetitions=args.eval_tasks, use_warmup_iters=False,
        print_timing=False, autocast_models="auto", device=args.device,
        data_generation_seed=args.eval_seed, precomputed_batches=batches)
    save_results_bundle(results, destination, experiment=experiment)
    shared.report_results(results, destination, args.eval_contexts, args.eval_tasks, arms=ARMS)
    print(f"Evaluation complete: {destination}", flush=True)


def protocol_for(repo, config, args):
    return {
        "version": VERSION, "train_scope": "scratch", "initialization": "shared_random_backbone_paired_relu_gates",
        "seed": args.seed, "arms": ARMS, "mlp_hidden_size": args.mlp_hidden_size,
        "base_config": config.to_dict(), "data_seed_namespace": "gate-pilot-v1",
        "position": "log1p_zero_based_row", "pretrained_checkpoint": None,
        "implementation_sha256": {name: shared.file_sha256(repo / name) for name in (
            "workbench/experiments/gate_scratch/train.py",
            "workbench/experiments/gate_scratch/_training.py", "PFNs/configs/fla/fla_config.py",
            "PFNs/configs/config_utils.py", "PFNs/pfns/model/deltanet_gate.py",
            "PFNs/pfns/model/backbones.py", "PFNs/pfns/model/fla_patches.py", "PFNs/pfns/train.py")},
    }


def main(argv=None):
    args = arguments(argv)
    repo, root = resolve_paths(args)
    print(f"New scratch experiment: {root}")
    print(f"All five arms: {args.epochs} x {args.steps_per_epoch} minibatches; "
          f"batch={args.batch_size}, accumulation={args.aggregate_k_gradients}; lr={args.lr}.")
    print("No pretrained checkpoints. All model parameters train, including both baselines.")
    print(f"Evaluation: {args.eval_tasks} shared tasks, contexts={args.eval_contexts}.")
    if args.stage == "plan":
        return
    sys.path.insert(0, str(repo / "PFNs"))
    import torch
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; activate the repository's VM environment")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device does not exist: {args.device}")
    shared.seed_everything(args.seed)
    config = build_config(args)
    digest = shared.ensure_manifest(root, protocol_for(repo, config, args),
                                    resume=args.resume, read_only=args.stage == "evaluate")
    with shared.run_lock(root):
        if args.stage in {"all", "evaluate"}:
            shared.evaluation_destination(root, args.eval_seed, args.eval_tasks, args.eval_label)
        provenance = root / "run_info.json"
        if not provenance.exists() and args.stage != "evaluate":
            try:
                commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                                 text=True, stderr=subprocess.DEVNULL).strip()
            except (OSError, subprocess.CalledProcessError):
                commit = None
            shared.atomic_json(provenance, {"pretrained_checkpoint": None, "repo_commit": commit,
                                           "python": sys.version, "torch": str(torch.__version__)})
        if args.stage in {"train", "all"}:
            for arm in ARMS if args.arm == "all" else [args.arm]:
                train_arm(root, arm, config, digest, args)
        if args.stage in {"all", "evaluate"}:
            evaluate(root, digest, args)


if __name__ == "__main__":
    main()
