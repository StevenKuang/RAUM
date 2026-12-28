<h1 align="center">RAUM</h1>

<p align="center"><b>RGB–IMU Active UAV Mapping</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.04350">Paper</a> ·
  <a href="https://stevenlk.xyz/activebench/">Project</a> ·
  <a href="https://github.com/StevenKuang/ActiveBench">ActiveBench</a> ·
  <a href="https://stevenlk.xyz/activebench/leaderboard/">Leaderboard</a>
</p>

A flying camera needs to decide which room to visit next. It also needs to
react when someone steps into its path. RAUM makes those decisions at
different rates while building a 3D Gaussian map.

**[Method](#how-it-works) · [Demo](#watch-a-flight) · [Run RAUM](#run-raum) · [Results](#paper-results)**

## How it works

<p align="center"><img src="docs/assets/raum_pipeline.jpg" width="100%" alt="Think updates the map and ranks goal views. Act uses recent depth and motion estimates to update the flight path."></p>

**Think** combines images and inertial measurements to estimate camera poses,
update a Gaussian map and rank goal views. **Act** checks the route every
half second using more recent monocular depth and motion estimates. It can
reroute while Think is still working on the next map.

RAUM receives **RGB, IMU and calibration**. It estimates pose and depth
without ground-truth segmentation or scene bounds. The planning volume is
fixed in its own coordinate frame.

[Follow a frame through both loops](docs/METHOD.md#two-loops) · [Source guide](docs/METHOD.md#code-map)

## Watch a flight

The companion ActiveBench repository includes a five-minute recording
of Apartment 1 at D3. Clone the projects side by side and run the commands
on this page from RAUM. Playback needs only Python 3.9+ and a browser.

```bash
git clone https://github.com/StevenKuang/ActiveBench.git
git clone https://github.com/StevenKuang/RAUM.git
cd RAUM
python3 ../ActiveBench/scripts/demo.py
```

The left panel is an evaluator view of the observed surface. Open
**Reconstruction & scores** to see what RAUM could render at the deadline.
The displayed coverage of **89.7%** belongs to this one recording.

## Run RAUM

On a [supported GPU machine](docs/INSTALL.md#requirements), use the ActiveBench
CLI to build the method and prepare the models. The following command runs
one 300 s headless flight with the paper's sensor delivery.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '../ActiveBench[viewer]'
activebench install raum
activebench run --method raum --scene apartment_1 --level d1 --recipe paper --out first
activebench view ../ActiveBench/runs/first
```

For a comparison using standard ROS sensor messages, omit `--recipe paper`
and choose a new output name. The paper used local references to sensor files
over ROS for RAUM. Transfer costs can change how far the camera gets.

[Prepare without flying](docs/INSTALL.md#first-flight) · [Change a policy or configuration](docs/INSTALL.md#change-the-method) · [Score a recording](docs/INSTALL.md#score-a-flight)

## Paper Results

Across **72 flights** in six scenes, RAUM spent an average of **266 of 300 s**
moving and observed **59.1 ± 1.5%** of the reference surface.

| Map evaluated | PSNR |
| --- | ---: |
| RAUM's map available at 300 s | 15.96 dB |
| RAUM's map after extra offline refinement | 17.84 dB |
| Common offline reconstruction of the recorded views | 21.09 ± 0.16 dB |

The ± values describe the spread of the three pass means. Recompute the row
from saved scores with standard Python.

```bash
python3 ../ActiveBench/scripts/paper_results.py --method raum
```

<p align="center"><img src="docs/assets/raum_results.jpg" width="76%" alt="Camera trajectory, deadline renders and comparison across six scenes"></p>

[Per-flight scores](https://github.com/StevenKuang/ActiveBench/blob/main/results/README.md) ·
[Metrics and inputs](https://github.com/StevenKuang/ActiveBench/blob/main/docs/BENCHMARK.md) ·
[Build checks](docs/BACKENDS.md)

## Citation

```bibtex
@article{kuang2026activebench,
  title   = {ActiveBench: Benchmarking Indoor Active Reconstruction in a World That Does Not Wait},
  author  = {Kuang, Liming and Velikova, Yordanka and Collorone, Luca and Moreau, Arthur and P{\'e}rez-Pellitero, Eduardo and Busam, Benjamin},
  journal = {arXiv preprint arXiv:2612.04350},
  year    = {2026}
}
```

## License and acknowledgements

The code written for RAUM is released under the [MIT license](LICENSE). RAUM's native estimator builds on
[VIGS-SLAM](https://github.com/cvg/VIGS-SLAM), [DROID-W](https://github.com/MoyangLi00/DROID-W) and
[DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM), and its planner on [R3CON](https://github.com/jkff00/R3CON);
these and the weights keep their own terms, listed with their licenses in [THIRD_PARTY.md](THIRD_PARTY.md).
