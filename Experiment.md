# Dataset A | Cross-protocol generalization in neuronal surrogates

## Compact handoff

- **Question.** Which injected currents best train a surrogate to predict voltage and spikes under unseen stimulation, and can coverage of ionic states explain directional transfer?
- **Decision.** Use paired nominal current statistics across square pulses, ramps, triangular waves and Ornstein–Uhlenbeck (OU) noise. Keep all four members of each pair of parameter values in the same split.
- **Completed.** The seed-42 debug run contains 64 paired IDs, 256 simulated traces. A fresh local rerun matched all 70 HDF5 datasets element for element and reproduced both JSON reports. Four automated tests passed.
- **Pending.** The [debug FNO pilot](#fno-debug-pilot) is complete. Production generation and multi-seed transfer experiments remain pending. Start with the square–OU comparison and check within-family accuracy first. Keep the final test set untouched during model selection.
- **Source of truth.** Use [the generator](dataset_generation/generate_dataset.py) and [debug configuration](dataset_generation/configs/dataset_a_debug.yaml). Earlier scripts in docs/ used a different design. Their results should stay separate.

## Reproduce the pilot

Run from the repository root. The verified source revision is `fb090141acdd1e5b04da59afc647452bef333c22`. The local environment used uv 0.11.10, CPython 3.12.13, NumPy 2.5.5 and h5py 3.16.0. Use [uv.lock](dataset_generation/uv.lock) for the complete dependency set.

```bash
uv sync --project dataset_generation --locked --python 3.12.13
uv run --project dataset_generation --locked pytest -q dataset_generation/tests
OUT=datasets/dataset_a_repeat
uv run --project dataset_generation --locked python dataset_generation/generate_dataset.py \
  --config dataset_generation/configs/dataset_a_debug.yaml --output "$OUT"
uv run --project dataset_generation --locked python dataset_generation/check_convergence.py \
  --dataset "$OUT/dataset.h5"
```

Choose an empty output directory. Generation automatically validates and plots. To continue an interrupted run in a readable HDF5 file, repeat the generation command with the same arguments plus `--resume`. Use `--protocol ou` and a separate output directory to isolate one family. [Usage guide](dataset_generation/README.md) includes standalone commands.

**Production run, planned only.** Use [dataset_a.yaml](dataset_generation/configs/dataset_a.yaml) in the same generator, omitting the output override. This produces 5,000/1,000/1,000 IDs per family for training/validation/testing in datasets/dataset_a, with batches of 256. Budget about 1.12 GB for uncompressed trace arrays. Changing split sizes redraws parameter pairs. Do not assume the pilot is a subset of production.

## Methods for the manuscript

### Design and sampling

We simulated a single fixed Hodgkin–Huxley neuron under four current-clamp protocols. Each of 64 parameter pairs generated four traces. The training, validation and test partitions contained 40, 12 and 12 paired IDs, respectively. Within each partition, 25% of IDs received weak stimulation and 75% received broad stimulation. We sampled mean current μ and standard deviation σ independently from uniform distributions within each regime, then shuffled the pairs within partitions.

| Regime | μ (µA/cm²) | σ (µA/cm²) | Train / validation / test IDs |
|---|---|---|---|
| Weak | −1 to 1 | 0.2 to 0.7 | 10 / 3 / 3 |
| Broad | 0 to 12 | 1 to 5 | 30 / 9 / 9 |

The [sampling code](dataset_generation/currents/sampling.py) uses NumPy default_rng with entropy [42, 0, split index] for the three partitions in order. Shape draws use [42, family index, sample ID], with indices 1 through 4 in table order below. Each OU trial stores an additional innovation seed. These streams preserve each waveform across batch sizes and single-family runs.

### Stimuli

Each 200 ms trace began and ended with 20 ms of zero current. During the intervening 160 ms, we held the injected current constant within each 0.1 ms bin. For the deterministic protocols we transformed the 1,600 active samples of the raw shape f by subtracting their mean, dividing by their population SD, multiplying by σ and adding μ. This matched active-window mean, variance and net charge across the deterministic families. Negative currents were allowed.

| Family | Shape before scaling and independent draws |
|---|---|
| [Square](dataset_generation/currents/square.py) | One rectangular pulse above a lower holding level. Draw duty ratio uniformly from 0.2 to 0.8, round the width to bins and sample onset uniformly over all valid bin positions. The lower level may be nonzero. |
| [Ramp](dataset_generation/currents/ramp.py) | Multiply the active bin index by +1 or −1 with equal probability. Slope magnitude follows from σ and the 159.9 ms separating first and last sample times. |
| [Triangle](dataset_generation/currents/triangle.py) | Draw K uniformly from integers 1–8 and phase φ uniformly over one cycle. At bin j, set u to the fractional part of K j / 1600 + φ and use f = 1 − 4 abs(u − 0.5). Frequencies span 6.25–50 Hz. |
| [OU](dataset_generation/currents/ou.py) | Draw correlation time τ log-uniformly from 1 to 20 ms. Start with a standard normal value x₀. Set a = exp(−0.1/τ) and xⱼ₊₁ = a xⱼ + √(1 − a²) εⱼ with independent standard normal innovations. Inject μ + σ xⱼ. |

For OU, μ and σ are stationary targets. We preserved the sampled process without clipping or trial-wise rescaling. In this pilot, absolute deviations of realized mean and SD from target reached 4.20 and 1.19 µA/cm², respectively. For deterministic stimuli the maximum deviation of either statistic was below 5.2 × 10⁻⁷ µA/cm². Report realized distributions alongside nominal matching.

### Biophysical model and integration

We used the [classical squid axon model](https://doi.org/10.1113/jphysiol.1952.sp004764) with fixed 6.3 °C kinetics. Membrane dynamics followed

```text
C_m dV/dt = I − g_Na m³h(V − E_Na) − g_K n⁴(V − E_K) − g_L(V − E_L)
dx/dt = α_x(V)(1 − x) − β_x(V)x,  x in {m,h,n}
```

Capacitance was 1 µF/cm². Maximum sodium, potassium and leak conductances were 120, 36 and 0.3 mS/cm², with reversal potentials +50, −77 and −54.387 mV. We initialized V at −65 mV and each gate at α/(α+β) at that voltage. This permits slight voltage drift during baseline. The [rate functions](dataset_generation/models/hodgkin_huxley.py) handle removable singularities at −40 and −55 mV.

We integrated the stored float32 input with [classical RK4](dataset_generation/solvers/rk4.py) in float64 using four 0.025 ms steps per sampling interval. We saved V, m, h and n as float32 at left endpoints 0 through 199.9 ms. Each known OU realization gives a deterministic HH response.

### Spike detection and numerical checks

[Spike detection](dataset_generation/utils/metrics.py) counted upward crossings from V < 0 to V ≥ 0 mV in intervals beginning in [20, 180) ms. We divided counts by 0.160 s for rate and linearly interpolated first-spike time relative to stimulation onset. Silent trials have NaN latency. No refractory filter was applied.

[Validation](dataset_generation/validate_dataset.py) regenerated inputs and parameters, verified splits and dimensions, checked finite values and gate bounds, and recomputed summary statistics. [Step refinement](dataset_generation/check_convergence.py) compared each saved trajectory to RK4 at 0.0125 ms using the same current and observation grid. It compared crossings in temporal order over the whole stored trace, including recovery. This checks integration error only. Sampling resolution and model validity require separate tests.

## Pilot results for the manuscript

Across 64 paired IDs, ramps produced 33 silent responses (51.6%), compared with 16 (25.0%) each for square pulses and OU drive. OU yielded the highest observed mean spike count (5.92) and ramps the lowest (3.08). These descriptive results pool the pilot partitions. The four traces per ID share parameters. Use the paired ID as the resampling unit for protocol comparisons.

| Family | Silent | One spike | ≥2 spikes | Mean spikes in 160 ms | Max trial voltage RMSE (mV) | Max crossing shift (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Square | 16 | 10 | 38 | 4.28125 | 0.000505 | 0.0000530 |
| Ramp | 33 | 5 | 26 | 3.078125 | 0.000304 | 0.0000144 |
| Triangle | 19 | 4 | 41 | 4.703125 | 0.005462 | 0.000558 |
| OU | 16 | 0 | 48 | 5.921875 | 0.004986 | 0.000630 |

Halving the integration step preserved spike counts in all 256 traces. The timing differences concern interpolated crossings and do not establish sub-grid experimental precision. Differences in response regimes motivate a transfer study. No surrogate performance or biological generality can be inferred from these simulations alone.

## Data and figures

The [pilot directory](datasets/dataset_a_debug/) contains [HDF5 data](datasets/dataset_a_debug/dataset.h5), [trial statistics](datasets/dataset_a_debug/statistics.csv), [validation](datasets/dataset_a_debug/validation.json), [convergence](datasets/dataset_a_debug/convergence.json), config.yaml, metadata.json and generation.log. The original run resumed for validation, so last_run_seconds is unsuitable for benchmarking. Compare array values rather than binary file hashes across output paths, as configuration metadata includes the directory.

- HDF5 schema 1.0 uses /time, /shared/{sample_id,regime,mu,sigma} and /splits/{train,val,test}. Each family group contains current, voltage, m, h, n, parameters and statistics. Each pilot trace array has shape (64, 2000). Use physical units and fit any normalization on source training data alone.
- **Figure 1.** [Current](datasets/dataset_a_debug/figures/current_examples.png) and [voltage](datasets/dataset_a_debug/figures/voltage_examples.png) from paired ID 18, selected as the nearest nominal pair to (6, 3). The shaded interval shows stimulation. This example illustrates waveform differences at nominal μ = 5.60 and σ = 2.84 µA/cm².
- **Figure 2.** [Realized current statistics](datasets/dataset_a_debug/figures/current_statistics.png) and [spiking distributions](datasets/dataset_a_debug/figures/spike_statistics.png) across all pilot IDs. Report silent trials explicitly.
- **Supplement.** [Gating traces](datasets/dataset_a_debug/figures/gating_variables.png) and [phase portraits](datasets/dataset_a_debug/figures/phase_portraits.png) show the same example. A single trajectory cannot quantify state-space coverage.

## Proposed article and remaining experiments

**Working title.** Cross-protocol generalization of neural operators for Hodgkin–Huxley dynamics

[Centofanti et al.](https://arxiv.org/abs/2406.02173) studied operator learning under rectangular pulses. [Druckmann et al.](https://doi.org/10.1371/journal.pcbi.1002133) examined stimulus choice in fitted conductance-based models. [Wang and Lu](https://doi.org/10.1109/CCSSTA69471.2026.11635332) reported complex drive and spike metrics. Verify the last paper’s train/test design in full before making priority claims. See the [focused literature review](docs/HH_protocol_transfer_review.pdf).

1. Compare a 1D FNO and GRU at equal training duration and comparable tuning budgets. Learn current trace to voltage trace. Keep true gates for analysis only. Tune on source validation data. Check future-input dependence before claiming online use.
2. Start with square and OU in both directions. Expand to a four-by-four train/test matrix and equal-budget leave-one-family-out mixtures. Report raw diagonal accuracy and transfer penalty F1(B→B) − F1(A→B) on identical target B trials.
3. Prespecify one-to-one spike matching within 1 ms, sensitivity at 0.5 and 2 ms, silent-trial false firing, count error, latency failures and voltage RMSE. Repeat at least five training seeds. Estimate paired 95% intervals over trial IDs and training runs.
4. Evaluate natural distributions and common support in realized mean, SD and temporal power. Report retained sample fractions and firing regimes. Check whether near-threshold state distances predict errors beyond current statistics. Compare targeted additions against equal amounts of random training data on independent trials.

## FNO debug pilot

We trained a residual temporal FNO on 40 square-current traces, selected the checkpoint on 12 square validation traces and evaluated 12 held-out paired IDs per family. The [training guide](neural_operator/README.md) contains commands and metric conventions. See the [debug configuration](neural_operator/configs/fno_debug.yaml) and [saved results](runs/dataset_a_debug/fno/square/seed_42/evaluation/metrics.csv).

Training used seed 42, 4 blocks, width 32, 32 Fourier modes, 128 right-padding bins, AdamW (initial learning rate 0.001, weight decay 0.0001), cosine annealing, batch size 8 and 20 epochs on CPU. The model learned standardized voltage from standardized current and normalized time. Both standardizations used only the square training split. Normalized training MSE fell from 1.00134 to 0.75780 and validation MSE from 1.06193 to 0.86400. Epoch 20 had the lowest validation loss.

| Target | Mean trial RMSE (mV) | Training-mean predictor RMSE (mV) | TP / FP / FN | Pooled F1 |
|---|---:|---:|---:|---:|
| Square | 9.635 | 11.502 | 0 / 0 / 38 | 0.000 |
| Ramp | 7.067 | 8.524 | 1 / 1 / 26 | 0.069 |
| Triangle | 10.604 | 12.742 | 1 / 0 / 46 | 0.042 |
| OU | 14.701 | 15.897 | 2 / 1 / 69 | 0.054 |

The constant predictor used the source training voltage mean (−61.624 mV). Each saved test reference and spike count was checked against the source HDF5 file. Predicted voltage never reached 0 mV on square test trials. This verifies the training and evaluation workflow, but the poor within-family event accuracy precludes interpreting these errors as evidence of protocol transfer. The single seed and tiny debug partitions are for pipeline verification only. Use source validation spike recall alongside voltage error in subsequent development.
