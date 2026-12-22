# Dataset A neural operator experiments

Run from the repository root. This project has its own uv environment and lockfile (Python 3.11, PyTorch 2.11). The sibling dataset generator uses a separate environment. The debug commands require datasets/dataset_a_debug/dataset.h5. If missing, run the sibling generator with dataset_generation/configs/dataset_a_debug.yaml first.

## Reproduce the square-current pilot

```bash
uv sync --project neural_operator --locked
uv run --project neural_operator pytest -q neural_operator/tests
uv run --project neural_operator python neural_operator/train.py --config neural_operator/configs/fno_debug.yaml --train-protocol square --seed 42
RUN=runs/dataset_a_debug/fno/square/seed_42
uv run --project neural_operator python neural_operator/evaluate.py --checkpoint "$RUN/checkpoints/best.pt" --test-protocols square ramp triangle ou
uv run --project neural_operator python neural_operator/visualize.py --run-dir "$RUN"
uv run --project neural_operator python neural_operator/summarize.py --runs-dir runs/dataset_a_debug/fno
```

The included pilot already occupies that run path. For a fresh repeat, copy the YAML and change experiment.output_dir, then adjust RUN and --runs-dir. Training refuses to replace a run. For an interrupted job repeat the original training command with --resume. This loads last.pt, checks the config and dataset digest and resumes at the next epoch. Evaluation replaces the requested checkpoint's evaluation files, so specify all desired targets together. Visualization and summaries use best.pt results. A different checkpoint writes to evaluation_<stem>.

## Model and data

- Residual 1D FNO adapted from the supplied fno.py. Input is globally standardized current and a time coordinate scaled to [0,1]. Outputs are full-trace voltage. Fourier mixing uses future current and is suitable for offline simulation. No protocol labels, gate states or ground-truth voltage are model inputs.
- Only source training data determine normalization. Validation uses source protocols and selects the lowest validation loss. HDF5 arrays are loaded by split in memory. Auto device uses CUDA when available, otherwise CPU. Float32 with complex64 spectral weights. Parameter count includes both real components of complex weights.
- Configurable losses are mse (standardized voltage), relative_l2 (physical voltage) and derivative (standardized MSE plus weighted squared first-difference error per ms). AdamW and cosine annealing are fixed. Training losses reflect minibatches before each update, validation uses end-of-epoch weights.
- The debug configuration runs 20 epochs on 40 training and 12 validation IDs. The full configuration requires datasets/dataset_a/dataset.h5. Keep the final test partition isolated during model development.

## Batch experiments

Preview without training using

```bash
uv run --project neural_operator python neural_operator/run_experiments.py --config neural_operator/configs/experiments/single_protocol.yaml --dry-run
```

Remove --dry-run to execute the selected design. The supplied batch plans use the full configuration and five training seeds. single_protocol trains four sources, leave_one_out trains each three-source combination, mixed_protocol trains all four together. For mixtures each training ID contributes one waveform, allocated by seeded permutation across sources. Validation uses every source on every validation ID. Batch jobs run sequentially. Use separate output roots for different architectures, hyperparameters or cohorts.

## Output and metric definitions

- Each source/seed directory contains config.yaml, metadata.json, normalization.json, model_summary.txt, training.log, history, checkpoints, evaluation and figures. Checkpoints include the configuration, model, optimizer, scheduler, Torch RNG, history, normalization and input fingerprint. Training time sums epoch durations without checkpoint writes. Inference timing includes batch transfers and excludes HDF5 loading and scoring. These small runs are not hardware benchmarks.
- evaluation/predictions.h5 holds /time and one group per target. Each contains sample_id, current, voltage_true, voltage_pred, counts, variable-length spike times in ms and per-trial metrics. Use sample_id to join the target to the original gates. Metrics use physical units. metrics.csv and metrics.json summarize each target. per_sample_metrics.csv contains the underlying rows.
- RMSE and relative L2 are averaged across traces (relative L2 is a fraction). The subthreshold estimate excludes 2 ms before through 3 ms after either detected spike. Primary events are interpolated 0 mV upcrossings during stimulation. Match one-to-one within 1 ms with minimum timing cost at maximum cardinality. F1 pools events. Sensitivity uses 0.5 and 2 ms. Both-silent trial F1 is undefined. Timing MAE uses matched events. Latency uses trials where both fire. Undefined values are null in JSON or NaN in numerical tables.
- eFEL is supplementary and uses its own detection defaults with strict stimulation bounds. Sequence features are means per trace before comparison. eFEL peak times and intervals do not define primary spike matching.
- summary contains aggregated tables, matrices, PNG/PDF figures and LaTeX. Penalties require the target diagonal with matching seeds. Positive penalty means lower F1 or higher relative L2 than target-trained performance. Ranking requires the full square matrix. Intervals use 1,000 paired bootstrap draws over training seeds and test IDs, conditional on defined values. With one seed, only trial uncertainty is measured.
