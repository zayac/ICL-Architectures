# DeltaNet gates trained from scratch

This experiment compares five final-state DeltaNet models with the `Comb_ST` sequence mode. The models start from the same seeded random backbone and train on paired synthetic batches and context/query splits. All parameters train in every model. The MLP gates reproduce the original random projection at initialization, and the learned position terms start at zero.

| Model | Gate |
| --- | --- |
| `a_no_decay` | Original sigmoid projection |
| `b_position` | Original projection with a learned log-position term |
| `c_mlp` | Replacement MLP |
| `d_mlp_position` | Replacement MLP with a log-position input |
| `fs_decay256` | Original sigmoid projection multiplied by `256 / (256 + t)` at row position `t` |

The reference run used 12 layers, hidden size 320, four heads, and 40,000 minibatches per model (20 epochs × 2,000 minibatches). Each minibatch contains eight synthetic tasks with sequences of up to 1,000 rows. Training used seed 0 and accumulated gradients over two minibatches, with 20,000 successful optimizer updates per model. The [training protocol](reference/training_protocol.json) records the optimizer, schedule, validation settings, and implementation fingerprints.

## Run

Follow the [workbench setup](../../README.md#setup), then run from the repository root in the activated environment. Training and evaluation use a CUDA GPU. The TabArena stage reads datasets from OpenML.

```bash
python -m workbench.experiments.gate_scratch.train --stage train --device cuda:0
python -m workbench.experiments.gate_scratch.evaluate --stage all --device cuda:0 --tasks 500
```

Training stores checkpoints and history under `workbench/results/gate_scratch_40000mb_seed0`. Add `--resume` with the same training settings to continue an interrupted run. The evaluation writes to `workbench/results/scratch_gate_table7`. Use `--gate-run` to select a custom training directory and `--output-root` to write a new evaluation. The `synthetic` and `tabarena` stages can run separately with matching settings.

For a short smoke test, train all five models for two minibatches each and evaluate one shared synthetic task at two context lengths.

```bash
python -m workbench.experiments.gate_scratch.train --stage train --device cuda:0 \
    --run-name gate_scratch_smoke --epochs 1 --steps-per-epoch 2 --validation-batches 1
python -m workbench.experiments.gate_scratch.evaluate --stage synthetic --device cuda:0 \
    --gate-run workbench/results/gate_scratch_smoke --tasks 1 --contexts 250,1000 \
    --output-root workbench/results/gate_scratch_smoke_eval
```

## Reference results

The synthetic evaluation uses seed 42 and 500 paired tasks with 100 held-out queries per task. All models see the same data, and each longer context extends the shorter prefix. The 11 context lengths range from 250 to 128,000 rows. TabArena uses five pinned OpenML datasets, five shared stratified folds per dataset, and ten ensemble configurations. The 125 evaluation rows cover every model, dataset, and fold. TabArena means give each dataset equal weight after averaging its folds.

| Model | Synthetic ROC AUC at 128k rows | TabArena mean ROC AUC | TabArena mean accuracy | TabArena mean log loss |
| --- | ---: | ---: | ---: | ---: |
| `a_no_decay` | 0.5893 | 0.8040 | 0.8664 | 0.3182 |
| `b_position` | 0.5926 | 0.8079 | 0.8695 | 0.3057 |
| `c_mlp` | 0.5891 | 0.8163 | 0.8771 | 0.3073 |
| `d_mlp_position` | 0.5888 | 0.8232 | 0.8749 | 0.3020 |
| `fs_decay256` | 0.7459 | 0.8556 | 0.9164 | 0.2236 |

Fixed decay had the highest synthetic ROC AUC at every evaluated context length and the best result on each of the three TabArena means. The results come from a single training seed at the 40,000-minibatch pilot budget.

- Synthetic tables for [ROC AUC](reference/synthetic/synthetic_roc_auc.csv), [accuracy](reference/synthetic/synthetic_acc.csv), and [cross-entropy](reference/synthetic/synthetic_ce.csv).
- TabArena tables for [ROC AUC](reference/tabarena/tabarena_roc_auc.csv), [accuracy](reference/tabarena/tabarena_accuracy.csv), and [log loss](reference/tabarena/tabarena_log_loss.csv), with [per-fold results](reference/tabarena/results.csv).
- The [evaluation manifest](reference/manifest.json) records the original implementation commit, checkpoint digests, runtime versions, and dataset IDs. The [synthetic](reference/synthetic/completion.json) and [TabArena](reference/tabarena/completion.json) completion records confirm coverage.
