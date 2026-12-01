"""Check the pinned TabArena protocol and separate evaluation stage outputs."""
from __future__ import annotations

import sys
from types import ModuleType

import pandas as pd
import pytest

from workbench.experiments.gate_scratch import evaluate as evaluation


def fake_module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    vars(module).update(attributes)
    monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize("missing_control", [False, True])
def test_tabarena_uses_shared_folds_and_requires_every_arm(monkeypatch, tmp_path, missing_control):
    args = evaluation.arguments(["--repo", str(tmp_path)])
    _, _, checkpoints = evaluation.resolve_paths(args)
    arms = tuple(checkpoints)

    class Classifier:
        models_in_memory = {"stale": object()}

        def __init__(self, **kwargs):
            assert not self.models_in_memory
            self.kwargs = kwargs

    def evaluate(**kwargs):
        assert kwargs["model_names"] == list(arms)
        assert len(kwargs["models"]) == len(arms)
        assert kwargs["n_splits"] == 5
        assert kwargs["dataset_ids"] == [46929, 46920, 46955, 46908, 46922]
        assert kwargs["max_samples"] == 1000000
        return pd.DataFrame([
            {"dataset": name, "dataset_num_rows": rows, "split": fold, "model": arm,
             "roc_auc": .6 + d / 100 + a / 1000 + fold / 10000,
             "accuracy": .7, "log_loss": .5}
            for d, (_, name, rows) in enumerate(evaluation.DATASETS)
            for fold in range(5) for a, arm in enumerate(arms)
            if not (missing_control and arm == "fs_decay256" and fold == 0)
        ])

    fake_module(monkeypatch, "pfns.scripts.tabpfn_interface", TabPFNClassifier=Classifier)
    fake_module(monkeypatch, "pfns.evaluation.evaluate", evaluate_on_openml=evaluate)
    if missing_control:
        with pytest.raises(RuntimeError, match=f"{25 * len(arms)} distinct"):
            evaluation.run_tabarena(args, checkpoints, tmp_path)
        assert (tmp_path / "results.csv").exists()
        assert not (tmp_path / "tabarena_roc_auc.csv").exists()
    else:
        evaluation.run_tabarena(args, checkpoints, tmp_path)
        table = pd.read_csv(tmp_path / "tabarena_roc_auc.csv", index_col=0)
        assert tuple(table.columns) == ("Rows", *arms)
        assert table.loc["Mean", arms[0]] == pytest.approx(.6202)
        assert len(pd.read_csv(tmp_path / "results.csv")) == 25 * len(arms)
    assert not Classifier.models_in_memory


def test_stage_reservations_remain_independent_and_refuse_overwrite(tmp_path):
    args = evaluation.arguments(["--repo", str(tmp_path)])
    _, root, checkpoints = evaluation.resolve_paths(args)
    protocol = evaluation.settings(args, checkpoints, hashes=False)
    evaluation.reserve_stages(root, protocol, ["synthetic"])
    evaluation.reserve_stages(root, protocol, ["tabarena"])
    with pytest.raises(FileExistsError):
        evaluation.reserve_stages(root, protocol, ["synthetic"])
    incompatible = dict(protocol, seed=7)
    with pytest.raises(ValueError, match="Manifest mismatch"):
        evaluation.reserve_stages(root, incompatible, ["unused_stage"])
