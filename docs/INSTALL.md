# Running RAUM

For the recorded Apartment D3 flight, see [Watch a flight](../README.md#watch-a-flight).
For a new recording, use the ActiveBench CLI below. The CLI calls the
[RAUM launcher](../docker/raum.sh) and the existing ActiveBench runtime.

## Requirements

- Linux on x86-64-v3, Bash, Python 3.12 and Docker Engine with the NVIDIA
  Container Toolkit. For rootless Podman with NVIDIA CDI, set
  `ACTIVEBENCH_ENGINE=podman` before setup.
- An idle NVIDIA GPU. The image targets compute capability 9.0 and 12.0.
  The paper used an RTX 5090 (32 GB) and eight CPU cores per flight.
  The Gaussian scenes require driver 580 or newer.
- Room for the [ActiveBench images](https://github.com/StevenKuang/ActiveBench/blob/main/docs/DEPLOYMENT.md#storage),
  the RAUM build, 1.68 GB of model files, a flight (roughly 7 GB) and scores.
- Read the [model](../THIRD_PARTY.md) and [scene terms](https://github.com/StevenKuang/ActiveBench/blob/main/THIRD_PARTY.md)
  before downloading. The apartment trial needs no account. Scoring uses
  gated reference data.

## Install

Start from two sibling checkouts. If you have them already, start in RAUM
and skip the two clone commands. Keep running the examples here from RAUM.

```bash
git clone https://github.com/StevenKuang/ActiveBench.git
git clone https://github.com/StevenKuang/RAUM.git
cd RAUM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '../ActiveBench[viewer]'
activebench install raum --dry-run
```

The preview works offline. On the GPU machine, install the method once.

```bash
activebench doctor
activebench install raum
```

The installer builds the simulator and evaluator if missing, builds RAUM,
fetches six model files, verifies the extensions and prepares two TensorRT
engines on the selected GPU. No other baseline is required. To check GPU
inference and the motion kernels on an idle device, use `docker/raum.sh check`.

The launcher uses `../ActiveBench/{data,work,runs}` by default. To place
these on another disk, set `ACTIVEBENCH_DATA_DIR`, `ACTIVEBENCH_WORK_DIR`
and `ACTIVEBENCH_OUT_DIR` to absolute paths before setup. If you keep the
repositories apart, export `ACTIVEBENCH_ROOT` and `RAUM_ROOT` and adjust
the editable install path above.

## First flight

Check the resolved settings before spending time on a full flight. After
setup, `--prepare-only` writes the inputs without a GPU run or scene download.

```bash
activebench run --method raum --scene apartment_1 --level d1 --recipe paper --out preview --prepare-only
cat ../ActiveBench/runs/preview/agent-options.json
```

Choose a new output name to start acquisition.

```bash
activebench run --method raum --scene apartment_1 --level d1 --recipe paper --out first
activebench view ../ActiveBench/runs/first
```

The launcher downloads and checks the scene, then runs a 300 s flight.
Setup and cleanup are outside the acquisition clock. The RAUM recipe
requires the full budget. Leave the viewer closed during timing comparisons.

For an exploratory run, use `activebench view --live` in a second terminal
with the same CLI environment. The [viewer](https://github.com/StevenKuang/ActiveBench/blob/main/docs/VIEWER.md)
reads evaluator logs and labels its display geometry as ground truth.

### Choose the sensor delivery

| CLI option | Sensor delivery | Use |
| --- | --- | --- |
| `--recipe benchmark` (default) | Standard ROS 2 sensor messages | Compare with other methods using the same message path |
| `--recipe paper` | Same-host file references in ROS 2 packets | Repeat the delivery used by the paper's 72 RAUM flights |

Both use the same real-time clock, RGB, IMU, calibration and agent settings.
The cost of moving sensor data can affect which frames and route fit in
the budget. Report the choice. Check `ros_sensor_payloads` in `submitted.json`.
The lower-level `docker/raum.sh run` retains the paper setting by default.

### Find a run

| In `../ActiveBench/runs/first/` | Contents |
| --- | --- |
| `episode.yaml` and `recipe.yaml` | Resolved benchmark and method settings |
| `agent-options.json` | Options passed to the agent |
| `submitted.json` | Command, transport and source identity |
| `runtime.log` | Simulator and launcher output |
| `episode/` | Recorded views, controller events and method outputs |

The verified terminal checkpoint is written alongside the run as
`first-checkpoint.json`. Keep it with the original recording.

## Change the method

Edit Python in `src/raum/` directly. To change the planner settings, make
a local recipe and edit `method_options`. For example, `admission_candidates`
sets the maximum number of ranked goals the planner checks.

```bash
cp configs/raum.yaml configs/my-run.yaml
activebench run --method raum --scene apartment_1 --level d1 \
  --config configs/my-run.yaml --out my-preview --prepare-only
cat ../ActiveBench/runs/my-preview/agent-options.json
```

This example uses the default benchmark transport. For a paired comparison,
keep the delivery, scene and level the same for both runs. Remove
`--prepare-only` and supply a fresh name to fly.

The launcher picks up saved Python and YAML edits, including uncommitted
files. The two checkouts remain separate. Protected estimator sources,
compiled extensions and GPU targets have [additional requirements](BACKENDS.md).
Keep the exact changes for any variant you report.

## Score a flight

[Request the evaluation package](https://github.com/StevenKuang/ActiveBench/blob/main/docs/REPRODUCE.md#evaluation-data).
Use the same image, data and output locations as for the original flight.
Run the scorer before trimming any recording.

```bash
(
  read -rsp 'Hugging Face read token: ' HF_TOKEN
  echo
  export HF_TOKEN
  ../ActiveBench/docker/activebench.sh paper install apartment_1
)
docker/raum.sh score first
activebench view ../ActiveBench/runs/first
```

Open **Reconstruction & scores**, or read `../ActiveBench/runs/first-scores/scores.json`.
The standalone scorer checks the terminal export, reports coverage on the
recorded stream and aligns the earliest exported camera with a rigid transform
of unit scale. GT references enter during evaluation.

| Field | Meaning |
| --- | --- |
| `native_at_deadline` | RAUM's authenticated Gaussian map available within 300 s |
| `common_offline` | Common reconstruction trained for 3,000 steps on the recorded views |
| `coverage_percent` | Percentage of the reference surface observed on this flight |

The extra refinement in the paper is a separate post-flight result. For
the aggregate row, use `activebench results --method raum`. A single flight
can visit different rooms even with the same start and seed.

## Campaign comparison

To run a formal cell with the baselines' sensor message delivery, first
install the scene and evaluation data. Then prepare the RAUM catalog and
use the same freeze, fly and score stages as ActiveBench.

```bash
../ActiveBench/docker/activebench.sh fetch --scenes apartment_1
docker/raum.sh recipe apartment_1 d1 --out comparison
export ACTIVEBENCH_PAPER_METHOD_CONFIG=/out/comparison.methods.yaml
export ACTIVEBENCH_PAPER_ROOTS=/work/roots/raum-pass1
docker/raum.sh paper freeze apartment_1 d1 raum
docker/raum.sh paper fly apartment_1 d1
docker/raum.sh paper score apartment_1 d1
```

A frozen plan checks its source, episode, input settings, reference views
and scoring recipe. Start a new group when these change. Keep results from
the two delivery choices separate.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| `clone RAUM` in the method list | Check the two repository names or set `RAUM_ROOT`. |
| Missing image or native record | Run `activebench install raum` with the same work directory and container engine. |
| Weight identity mismatch | Inspect the file and [catalog](../docker/methods/raum/weights.json). Keep the suspect file aside before repeating setup. |
| Engine, GPU or CUDA mismatch | Preserve the old engines for their original device. Use a separate data directory for the new device and repeat setup. |
| GPU ownership check fails | Inspect `nvidia-smi`. Start only when the device is idle. |
| Build runs out of memory | Reduce parallelism with `BUILD_JOBS=2 activebench install raum`. |
| No scores after a failed run | Inspect `runtime.log`, the cleanup record and the terminal checkpoint. The deadline check requires a complete recording. |
