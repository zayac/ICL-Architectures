"""Training, checkpoint, and reproducibility helpers for the gate comparison."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re


CONTEXTS = [250, 500, 750, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000]
VERSION = 1


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def protocol_digest(protocol):
    return hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def ensure_manifest(root, protocol, *, resume, read_only=False):
    root = Path(root)
    manifest = root / "protocol.json"
    digest = protocol_digest(protocol)
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous.get("protocol") != protocol or previous.get("protocol_sha256") != digest:
            raise ValueError("Existing output has a different source or protocol; choose a new --run-name")
        if not resume and not read_only:
            raise FileExistsError("Experiment exists; use --resume or a new --run-name")
    elif read_only:
        raise FileNotFoundError(f"No experiment manifest: {manifest}; run --stage train first")
    else:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"Refusing to use a nonempty directory without a manifest: {root}")
        root.mkdir(parents=True, exist_ok=True)
        with manifest.open("x") as stream:
            json.dump({"protocol": protocol, "protocol_sha256": digest}, stream, indent=2)
    return digest


def evaluation_destination(root, eval_seed, eval_tasks, eval_label=""):
    if eval_label and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", eval_label):
        raise ValueError("Evaluation label must be a simple name")
    suffix = f"_{eval_label}" if eval_label else ""
    destination = Path(root) / f"evaluation_seed{eval_seed}_tasks{eval_tasks}{suffix}"
    if destination.exists():
        raise FileExistsError(f"Evaluation output already exists: {destination}; use a new --eval-label")
    return destination


def output_path(root, *parts):
    """Reject links inside a resumed run that point outside its output directory."""
    root = Path(root).resolve()
    path = root.joinpath(*parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Output path escapes its experiment directory: {path}")
    return path


@contextmanager
def run_lock(root):
    path = root / ".run.lock"
    try:
        with path.open("x") as stream:
            stream.write(f"pid={os.getpid()}\n")
    except FileExistsError as error:
        raise RuntimeError(f"Experiment is locked: {path}. If a process was killed, verify it has stopped before removing the lock.") from error
    try:
        yield
    finally:
        path.unlink()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


@contextmanager
def isolated_rng(seed):
    import numpy as np
    import torch
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        seed_everything(seed)
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def batch_seed(seed, phase, epoch, step):
    # Keep the original seed namespace so the published run can be reproduced.
    message = f"gate-pilot-v1:{seed}:{phase}:{epoch}:{step}".encode()
    return int.from_bytes(hashlib.sha256(message).digest()[:4], "little")


class SeededPriorLoader:
    """Same original prior and shape sampler; paired, restartable fresh batches.

    Isolating data RNG also prevents different gate sizes or validation runs from
    changing the next training task. Generation is deliberately single-process.
    """
    def __init__(self, c, seed, epoch, steps, phase):
        priors = c.test_priors if phase == "validation" and c.test_priors else c.priors
        if len(priors) != 1:
            raise ValueError("Scratch training requires one synthetic prior")
        self.c, self.seed, self.epoch, self.steps, self.phase = c, seed, epoch, steps, phase
        self.get_batch = priors[0].create_get_batch_method()

    def __len__(self):
        return self.steps

    def __iter__(self):
        for step in range(self.steps):
            with isolated_rng(batch_seed(self.seed, self.phase, self.epoch, step)):
                shape = self.c.batch_shape_sampler.sample_batch_shape(epoch=self.epoch, step=step)
                batch = self.get_batch(**shape.as_get_batch_kwargs(), n_targets_per_input=self.c.n_targets_per_input)
                if batch.single_eval_pos is None:
                    batch.single_eval_pos = shape.single_eval_pos
                batch.optimizer_step_progress = shape.optimizer_step_progress
                batch.step = (self.epoch - 1) * self.steps + step
            yield batch


def capture_rng():
    import numpy as np
    import torch
    np_state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [np_state[0], np_state[1].tolist(), *np_state[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def validate_saved_checkpoint(checkpoint, arm, digest, *, require_complete=False):
    metadata = checkpoint.get("gate_experiment", {})
    if metadata.get("arm") != arm or metadata.get("protocol_sha256") != digest:
        raise ValueError(f"Checkpoint provenance does not match this experiment: {arm}")
    if metadata.get("train_scope") != "scratch":
        raise ValueError(f"Checkpoint training scope does not match this experiment: {arm}")
    if require_complete and not metadata.get("complete", False):
        raise ValueError(f"Finish training before evaluation: {arm}")


def save_arm(path, model, config, optimizer, scheduler, scaler, epoch, arm, digest,
             trainable_names, history, previous_grad_norm, *, complete):
    import torch
    payload = {"model_state_dict": model.state_dict(), "config": config.to_dict(), "epoch": epoch,
               "optimizer_state_dict": optimizer.state_dict() if optimizer else {},
               "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
               "scaler_state_dict": scaler.state_dict() if scaler else None,
               "rng_state": capture_rng(), "history": history,
               "previous_grad_norm": previous_grad_norm,
               "gate_experiment": {"version": VERSION, "arm": arm, "protocol_sha256": digest,
                                   "train_scope": "scratch",
                                   "complete": complete, "trainable_parameter_names": trainable_names}}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    atomic_json(path.parent / "training_history.json", history)


def report_results(results, destination, contexts, expected_tasks, *, arms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    issues, summary = [], {}
    titles = {"ce": "Cross entropy (lower is better)", "acc": "Accuracy", "roc_auc": "ROC AUC"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, (metric, title) in zip(axes, titles.items()):
        for arm in arms:
            means = []
            summary.setdefault(arm, {})[metric] = {}
            for length in contexts:
                values = results["metric_table"][arm][metric].get(length, [])
                finite = [float(v) for v in values if math.isfinite(float(v))]
                if len(values) != expected_tasks or len(finite) != expected_tasks:
                    issues.append(f"{arm}/{metric}/{length}: {len(finite)}/{expected_tasks} finite tasks")
                mean = sum(finite) / len(finite) if finite else None
                summary[arm][metric][str(length)] = mean
                means.append(mean if mean is not None else math.nan)
            ax.plot(contexts, means, marker="o", label=arm)
        ax.set(xscale="log", xlabel="Labelled context rows", title=title)
        ax.axvline(1000, color="grey", linestyle=":")
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.savefig(destination / "comparison.png", dpi=180)
    plt.close(fig)
    atomic_json(destination / "mean_metrics.json", summary)
    atomic_json(destination / "completion_check.json",
                {"expected_tasks": expected_tasks, "issues": issues, "oom_errors": results["oom_errors"]})
    if issues or any(results["oom_errors"].values()):
        raise RuntimeError("Evaluation incomplete; inspect completion_check.json")
