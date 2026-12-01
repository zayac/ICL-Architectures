"""Evaluate the five from-scratch DeltaNet gates on synthetic tasks and TabArena."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from ._training import CONTEXTS, file_sha256
from .train import ARMS


DATASETS = (
    (46929, "GiveMeSomeCredit", 150000),
    (46920, "customer_satisfaction_in_airline", 129880),
    (46955, "SDSS17", 78053),
    (46908, "APSFailure", 76000),
    (46922, "Diabetes130US", 71518),
)
DATASET_SOURCE = (
    "https://github.com/autogluon/tabarena/blob/main/packages/tabarena/src/tabarena/"
    "benchmark/task/metadata/data/curated_tabarena_dataset_metadata.csv"
)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("plan", "synthetic", "tabarena", "all"), default="plan")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--gate-run", type=Path,
                   default=Path("workbench/results/gate_scratch_40000mb_seed0"))
    p.add_argument("--output-root", type=Path,
                   default=Path("workbench/results/scratch_gate_table7"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tasks", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--contexts", default=",".join(map(str, CONTEXTS)))
    p.add_argument("--inference-batch-size", type=int, default=1)
    p.add_argument("--ensemble-size", type=int, default=10)
    a = p.parse_args(argv)
    try:
        a.contexts = [int(x) for x in a.contexts.split(",")]
    except ValueError:
        p.error("--contexts must be comma-separated integers")
    if not a.contexts or any(x < 1 for x in a.contexts) or a.contexts != sorted(set(a.contexts)):
        p.error("--contexts must be positive, distinct, and increasing")
    if min(a.tasks, a.inference_batch_size, a.ensemble_size) < 1 or a.seed < 0:
        p.error("tasks/batch size/ensemble size must be positive; seed must be non-negative")
    return a


def resolve_paths(args):
    repo = args.repo.expanduser().resolve()
    gate = (repo / args.gate_run.expanduser()).resolve()
    root = (repo / args.output_root.expanduser()).resolve()
    checkpoints = {
        arm: (gate / "models" / arm / "checkpoint.pt").resolve() for arm in ARMS
    }
    for source in (gate, *checkpoints.values()):
        if root == source or root in source.parents or source in root.parents:
            raise ValueError(f"Output overlaps source: {root} and {source}")
    return repo, root, checkpoints


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def settings(args, checkpoints, *, hashes):
    return {
        "version": 1, "script_sha256": file_sha256(Path(__file__)),
        "checkpoints": {arm: {"path": str(path), **({"sha256": file_sha256(path)} if hashes else {})}
                        for arm, path in checkpoints.items()},
        "device": args.device, "seed": args.seed, "train_scope": "scratch",
        "synthetic": {"contexts": args.contexts, "tasks": args.tasks,
                      "features": 10, "classes": 5, "queries": 100, "task": "tabular_prior"},
        "tabarena": {"datasets": list(map(list, DATASETS)), "dataset_source": DATASET_SOURCE,
                     "max_samples": 1000000, "max_features": 20, "max_classes": 10,
                     "folds": 5, "ensemble_size": args.ensemble_size,
                     "inference_batch_size": args.inference_batch_size,
                     "sample_order_permutation": True, "preprocess_transforms": ["none", "power"]},
    }


def reserve_stages(root, protocol, stages):
    # Check every requested stage before reserving any; partial runs are never overwritten.
    for stage in stages:
        if (root / stage).exists() or (root / stage).is_symlink():
            raise FileExistsError(f"Stage already exists: {root / stage}; choose a fresh --output-root")
    manifest = root / "manifest.json"
    if manifest.is_symlink():
        raise ValueError("Refusing a symlinked manifest")
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise ValueError("Manifest mismatch: checkpoint bytes or evaluation settings changed")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Unrecognized nonempty output root: {root}")
        root.mkdir(parents=True, exist_ok=True)
        write_json(manifest, protocol)
    for stage in stages:
        (root / stage).mkdir()


def write_table(directory, name, table, index_label):
    """Save numeric CSV and dependency-free Markdown, and print the latter."""
    table.to_csv(directory / f"{name}.csv", index_label=index_label, mode="x")
    headings = [index_label, *map(str, table.columns)]
    lines = ["| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"]
    for index, row in table.iterrows():
        cells = [str(index)] + [str(int(v)) if col == "Rows" and math.isfinite(v)
                                else (f"{v:.4f}" if math.isfinite(v) else "—")
                                for col, v in row.items()]
        lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    with (directory / f"{name}.md").open("x", encoding="utf-8") as stream:
        stream.write(text)
    print(f"\n{name}\n{text}")


def run_synthetic(args, checkpoints, directory):
    import pandas as pd
    from pfns.experiments.model_benchmarks.evaluation import evaluate_models_over_seqlens
    from pfns.experiments.model_benchmarks.fixed_batches import resolve_fixed_batches
    from pfns.experiments.model_benchmarks.io import save_results_bundle
    from pfns.experiments.model_benchmarks.models import load_models_for_benchmark

    arms = tuple(checkpoints)
    experiment = {"name": "scratch_gate_table7_synthetic", "num_classes": 5, "num_features": 10,
                  "num_test_samples": 100, "num_repetitions": args.tasks,
                  "data_generation_seed": args.seed, "use_warmup_iters": False,
                  "print_timing": False, "seqlen_list": args.contexts}
    batches = resolve_fixed_batches(experiment=experiment, output_root=directory,
                                    default_device=args.device, wandb={"enabled": False})
    specs = {arm: {"base_path": str(path.parent), "checkpoint_name": path.name}
             for arm, path in checkpoints.items()}
    models, configs = load_models_for_benchmark(specs, device=args.device)
    results = evaluate_models_over_seqlens(
        models=models, configs=configs, seqlen_list=args.contexts, num_features=10, num_classes=5,
        number_of_test_samples=100, number_of_repetitions=args.tasks, use_warmup_iters=False,
        autocast_models="auto", device=args.device, data_generation_seed=args.seed,
        precomputed_batches=batches)
    save_results_bundle(results, directory, experiment=experiment)
    issues = []
    if any(results.get("oom_errors", {}).values()):
        issues.append("One or more models ran out of memory")
    for arm in arms:
        for metric in ("roc_auc", "acc", "ce"):
            for length in args.contexts:
                values = results.get("metric_table", {}).get(arm, {}).get(metric, {}).get(length, [])
                if len(values) != args.tasks or not all(math.isfinite(v) for v in values):
                    issues.append(f"{arm}/{metric}/{length}: missing or non-finite tasks")
    write_json(directory / "completion.json", {"complete": not issues, "issues": issues})
    if issues:
        raise RuntimeError("Synthetic evaluation incomplete; raw results saved. " + "; ".join(issues))
    for metric in ("roc_auc", "acc", "ce"):
        table = pd.DataFrame({arm: [sum(results["metric_table"][arm][metric][n]) / args.tasks
                                    for n in args.contexts] for arm in arms}, index=args.contexts)
        write_table(directory, f"synthetic_{metric}", table, "Context rows")
    plot_synthetic_comparison(args, results, arms, directory / "synthetic_comparison.png")


def plot_synthetic_comparison(args, results, arms, destination):
    """Plot the learned gates against the explicit-decay target on shared tasks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    try:
        titles = {"ce": "Cross entropy (lower is better)", "acc": "Accuracy", "roc_auc": "ROC AUC"}
        for ax, (metric, title) in zip(axes, titles.items()):
            for arm in arms:
                means = [sum(results["metric_table"][arm][metric][n]) / args.tasks
                         for n in args.contexts]
                style = {"color": "black", "linestyle": "--", "linewidth": 2.4} if arm == "fs_decay256" else {}
                ax.plot(args.contexts, means, marker="o", label=arm, **style)
            ax.set_xscale("log")
            ax.set_xlabel("Labelled context rows")
            ax.set_title(title)
            ax.grid(alpha=.25)
        axes[0].legend(fontsize=8)
        with destination.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=160)
    finally:
        plt.close(fig)


def run_tabarena(args, checkpoints, directory):
    import numpy as np
    from pfns.evaluation.evaluate import evaluate_on_openml
    from pfns.scripts.tabpfn_interface import TabPFNClassifier

    arms = tuple(checkpoints)
    TabPFNClassifier.models_in_memory.clear()
    try:
        models = [TabPFNClassifier(
            base_path=path.parent, model_string=path.name, device=args.device,
            N_ensemble_configurations=args.ensemble_size, preprocess_transforms=["none", "power"],
            batch_size_inference=args.inference_batch_size, sample_order_permutation=True,
            seed=args.seed) for path in checkpoints.values()]
        results = evaluate_on_openml(
            models=models, model_names=list(arms), dataset_ids=[did for did, _, _ in DATASETS],
            max_samples=1000000, max_features=20, max_classes=10, n_splits=5,
            random_state=args.seed)
    finally:
        TabPFNClassifier.models_in_memory.clear()
    id_map = {name: did for did, name, _ in DATASETS}
    if "dataset" in results.columns:
        results["dataset_id"] = results["dataset"].map(id_map)
    results.to_csv(directory / "results.csv", index=False, mode="x")
    expected = {(name, split, arm) for _, name, _ in DATASETS for split in range(5) for arm in arms}
    required = ["dataset", "split", "model", "dataset_num_rows", "roc_auc", "accuracy", "log_loss"]
    issues = []
    if not set(required) <= set(results.columns):
        issues.append("Missing required result columns")
    else:
        actual = list(results[["dataset", "split", "model"]].itertuples(index=False, name=None))
        if set(actual) != expected or len(actual) != len(expected):
            issues.append(f"Expected exactly {len(expected)} distinct dataset/fold/model results")
        if not np.isfinite(results[["roc_auc", "accuracy", "log_loss"]].to_numpy()).all():
            issues.append("Non-finite ROC-AUC, accuracy, or log loss")
        expected_rows = {name: rows for _, name, rows in DATASETS}
        if not results["dataset_num_rows"].eq(results["dataset"].map(expected_rows)).all():
            issues.append("Dataset row counts do not match the full paper datasets")
    write_json(directory / "completion.json", {"complete": not issues, "issues": issues,
               "expected_dataset_ids": list(id_map.values()), "result_rows": len(results)})
    if issues:
        raise RuntimeError("TabArena evaluation incomplete; raw results saved. " + "; ".join(issues))
    for metric in ("roc_auc", "accuracy", "log_loss"):
        table = results.groupby(["dataset", "model"])[metric].mean().unstack("model")
        table = table.reindex(index=[name for _, name, _ in DATASETS], columns=list(arms))
        table.loc["Mean"] = table.mean(axis=0)
        table.insert(0, "Rows", [rows for _, _, rows in DATASETS] + [float("nan")])
        write_table(directory, f"tabarena_{metric}", table, "Dataset")


def validate_checkpoints(checkpoints):
    """Reject incomplete or mixed scratch runs before reserving output."""
    import torch

    protocol_hash = None
    for arm, treatment in ARMS.items():
        # Native torch.save checkpoints support mmap, avoiding materializing all
        # optimizer/model tensors just to inspect the provenance and config.
        checkpoint = torch.load(checkpoints[arm], map_location="cpu", weights_only=False, mmap=True)
        metadata = checkpoint.get("gate_experiment", {})
        if metadata.get("arm") != arm or metadata.get("train_scope") != "scratch":
            raise ValueError(f"Expected scratch checkpoint for {arm}: {checkpoints[arm]}")
        if metadata.get("complete") is not True:
            raise ValueError(f"Finish scratch training before evaluation: {arm}")
        digest = metadata.get("protocol_sha256")
        if not isinstance(digest, str) or not digest:
            raise ValueError(f"Missing experiment provenance: {arm}")
        if protocol_hash is None:
            protocol_hash = digest
        elif digest != protocol_hash:
            raise ValueError("Checkpoints come from different experiment protocols")
        backbone = checkpoint.get("config", {}).get("model", {}).get("backbone", {})
        if (backbone.get("deltanet_gate_variant", "none") != treatment["gate_variant"]
                or backbone.get("deltanet_beta_decay") != treatment["beta_decay"]):
            raise ValueError(f"Unexpected gate architecture or decay setting in {arm}")
        if (backbone.get("model_type") != "deltanet"
                or backbone.get("sequence_mode") != "Comb_ST"
                or backbone.get("final_state_readout") is not True
                or (arm == "fs_decay256" and backbone.get("deltanet_beta_decay_t0") != 256)):
            raise ValueError(f"Unexpected scratch architecture or decay constant in {arm}")
        epoch = checkpoint.get("epoch")
        names = metadata.get("trainable_parameter_names")
        if (not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 1
                or not isinstance(names, list) or not names):
            raise ValueError(f"Expected a trained scratch model, not a frozen or initial snapshot: {arm}")
        del checkpoint


def main(argv=None):
    args = arguments(argv)
    repo, root, checkpoints = resolve_paths(args)
    if args.stage == "plan":
        print(json.dumps({"output_root": str(root), **settings(args, checkpoints, hashes=False)}, indent=2))
        return
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint missing: {path}")
        with path.open("rb") as stream:
            if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"Checkpoint is a Git LFS pointer; download its contents first: {path}")
    if not (repo / "PFNs" / "pfns" / "run_evaluation_cli.py").is_file():
        raise ValueError(f"--repo is not the ICL-Architectures checkout: {repo}")
    import torch
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use the repository's CUDA environment or --device cpu")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device does not exist: {args.device}")
    validate_checkpoints(checkpoints)
    protocol = settings(args, checkpoints, hashes=True)
    protocol["runtime"] = {"torch_version": str(torch.__version__), "cuda_version": torch.version.cuda}
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              check=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = None
    protocol["repo_head"] = head
    stages = ["synthetic", "tabarena"] if args.stage == "all" else [args.stage]
    reserve_stages(root, protocol, stages)
    sys.path.insert(0, str(repo / "PFNs"))
    for stage in stages:
        {"synthetic": run_synthetic, "tabarena": run_tabarena}[stage](args, checkpoints, root / stage)
    print(f"Saved comparison to {root}")


if __name__ == "__main__":
    main()
