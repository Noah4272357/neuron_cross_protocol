# Dataset A · paired current-clamp simulations

Run from the repository root with uv. The lockfile and virtual environment live in dataset_generation.

```bash
uv sync --project dataset_generation --locked
uv run --project dataset_generation pytest -q dataset_generation/tests
uv run --project dataset_generation python dataset_generation/generate_dataset.py --config dataset_generation/configs/dataset_a_debug.yaml --output datasets/debug_repeat
```

Debug uses 40/12/12 paired IDs. The full command below generates 5000/1000/1000 per family (28,000 simulations, about 1.12 GB uncompressed traces).

```bash
uv run --project dataset_generation python dataset_generation/generate_dataset.py --config dataset_generation/configs/dataset_a.yaml
```

Use a new empty directory or append --resume with identical arguments to continue from flushed batches in a readable HDF5 file. For a single family append e.g. --protocol ou --output datasets/ou_only. Paths are relative to the working directory. Inspect a completed debug file with

```bash
uv run --project dataset_generation python dataset_generation/validate_dataset.py --dataset datasets/dataset_a_debug/dataset.h5
uv run --project dataset_generation python dataset_generation/visualize_dataset.py --dataset datasets/dataset_a_debug/dataset.h5
uv run --project dataset_generation python dataset_generation/check_convergence.py --dataset datasets/dataset_a_debug/dataset.h5
```

The last command reintegrates every trace at half the internal step. It measures agreement on the same sampled input and output grid. It does not check the 0.1 ms sampling approximation.

## Conventions

- Classical squid HH at 6.3 °C. Initialize gates at steady state for -65 mV, then run 20 ms at zero current. Voltage can drift slightly before stimulation.
- Each current sample holds for one 0.1 ms bin. State samples are left endpoints at 0 through 199.9 ms. RK4 uses float64 arithmetic and four substeps on the exact stored current. The stimulus occupies [20,180) ms. All times are in ms, voltage in mV and current density in µA/cm².
- Within each split, draw 25% weak and 75% broad parameter pairs. Shapes use per-family, per-ID random streams. Square means a single high pulse over a lower holding level. Onset is relative to stimulation start. Ramp endpoints are first and last active values. Triangle phase is in cycles, frequency in Hz. Normalize these three shapes using active population SD. OU uses an exact stationary discrete transition, with no clipping or per-trace normalization. OU mean and SD are ensemble targets. No response balancing is applied.
- Statistics count upward zero crossings in stimulation intervals, interpolating first latency relative to stimulus onset (NaN if silent). Rate in Hz is count divided by stimulus seconds. The convergence check compares all crossings across the entire stored trajectory, including recovery.

## HDF5 layout

/time is shared. /shared contains sample_id, regime, mu, sigma. /splits contains train, val, test row indices shared across protocols. Each of /square, /ramp, /triangle, /ou contains current, voltage, m, h, n as raw float32 [trial,time] arrays plus parameters and statistics groups. Root attributes include config (JSON), schema_version and complete. Keep paired IDs together and fit any scaling on source training data only.

```python
import h5py
with h5py.File("datasets/dataset_a_debug/dataset.h5") as f:
    ids = f["splits/train"][:]
    x = f["square/current"][ids]
    y = f["square/voltage"][ids]
```

The run directory also contains config.yaml, metadata.json, generation.log, statistics.csv, validation.json and figures. The optional refinement check writes convergence.json.
