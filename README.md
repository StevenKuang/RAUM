<h1 align="center">RAUM</h1>

<p align="center"><strong>RGB-IMU Active UAV Mapping</strong></p>

<p align="center">
  Liming&nbsp;Kuang, Yordanka&nbsp;Velikova, Luca&nbsp;Collorone, Arthur&nbsp;Moreau, Eduardo&nbsp;Pérez-Pellitero, Benjamin&nbsp;Busam
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.04350">Paper</a>&nbsp;·
  <a href="https://stevenlk.xyz/activebench/#raum">Project&nbsp;page</a>&nbsp;·
  <a href="https://stevenlk.xyz/activebench/#video">Video</a>&nbsp;·
  <a href="https://github.com/StevenKuang/ActiveBench">ActiveBench</a>&nbsp;·
  <a href="https://stevenlk.xyz/activebench/leaderboard/">Leaderboard</a>
</p>

**RAUM** is our RGB–IMU reference system for active 3D reconstruction in [ActiveBench](https://github.com/StevenKuang/ActiveBench).
It **plans while it flies**, without ground-truth poses, depth, segmentation or scene bounds.

[![RAUM in Apartment 1 at D3. The camera view, pixel reliability, estimated depth, map and ranked goals are shown alongside the Think and Act timelines.](docs/assets/flight.webp)](https://stevenlk.xyz/activebench/#raum)

*Apartment 1 · D3. The drone, its trail and the moving actors on the floor plan are ground-truth overlays for visualization.*

<p align="center">
  <strong><a href="#how-it-works">How&nbsp;It&nbsp;Works</a>&nbsp;·
  <a href="#watch-a-flight">Watch&nbsp;a&nbsp;Flight</a>&nbsp;·
  <a href="#run-raum">Run&nbsp;RAUM</a>&nbsp;·
  <a href="#paper-results">Paper&nbsp;Results</a></strong>
</p>

## How it works

The Gaussian map represents the static scene and cannot tell the drone what currently stands in its way.
RAUM keeps a second, short-term map and runs two loops at different rates.

![RAUM takes RGB at 10 Hz and IMU measurements at 100 Hz. Think estimates poses, builds a Gaussian map and ranks goals. Act updates a local grid and checks the route.](docs/assets/raum_pipeline.png)

**Think · Where to go?** The Think loop estimates keyframe poses and builds a 3D Gaussian map. Pixels whose features disagree across views carry less weight. About every 5 s, it ranks candidate views by what the map has not observed or still renders poorly, accounting for the time it takes to fly there.

**Act · Can we get there safely?** The Act loop predicts depth from the latest image and updates a grid of free and occupied space. Every 0.5 s, it checks the route to the best reachable goal. If someone steps into the drone’s path, Act can reroute or brake while Think is still updating the map.

[Inputs and planning assumptions](docs/METHOD.md#inputs) · [Follow a frame through both loops](docs/METHOD.md#two-loops) · [Source guide](docs/METHOD.md#code-map)

## Watch a flight

Replay the five-minute **Apartment 1 · D3** recording with Python 3.9+ and a browser. The recording ships with ActiveBench and runs offline without a GPU, ROS or Docker.

```bash
git clone https://github.com/StevenKuang/ActiveBench.git
python3 ActiveBench/scripts/demo.py
```

The left panel shows the surface observed along the flight, computed by the evaluator using ground-truth poses, depth and masks. Open **Reconstruction & scores** to see RAUM’s own map at 300 s. The **89.7%** coverage shown in the viewer is for this recording.

## Run RAUM

On a [supported GPU machine](docs/INSTALL.md#requirements), clone RAUM next to ActiveBench. From the same parent directory, run

```bash
git clone https://github.com/StevenKuang/RAUM.git
cd RAUM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '../ActiveBench[viewer]'
activebench install raum
```

Start one 300 s flight in Apartment 1 and open the recording when it finishes.

```bash
activebench run --method raum --scene apartment_1 --level d1 \
  --recipe paper --out first
activebench view ../ActiveBench/runs/first
```

The paper used ROS 2 packets with references to local sensor files. To use standard ROS 2 sensor messages, omit `--recipe paper` and choose a new output name. [Sensor delivery](docs/INSTALL.md#choose-the-sensor-delivery) can affect how much of the scene the drone sees in five minutes.

[Prepare without flying](docs/INSTALL.md#first-flight) · [Change the method](docs/INSTALL.md#change-the-method) · [Score a flight](docs/INSTALL.md#score-a-flight)

## Paper Results

Across 72 flights in six scenes at four dynamic levels, RAUM spent an average of **266 of 300 s** in motion. Among the nine methods, it achieved the highest mean surface coverage (**59.1 ± 1.5%**) and common-backend PSNR (**21.09 ± 0.16 dB**).

[![Four-room apartment at D3. The camera image, a rendering from RAUM’s map at the deadline and a rendering after about 30 seconds of additional refinement.](docs/assets/camera-vs-map.webp)](https://stevenlk.xyz/activebench/#raum)

*Four-room apartment · D3. From left to right, the camera view, RAUM’s map at 300 s and the same map after about 30 s of extra refinement.*

| Reconstruction | PSNR |
| --- | ---: |
| RAUM’s online map at 300 s | 15.96 dB |
| RAUM’s map after extra refinement, outside the budget and unranked | 17.84 dB |
| Common offline reconstruction of RAUM’s recorded views | 21.09 ± 0.16 dB |

To compare the views each method collected, ActiveBench trains the same offline 3DGS backend with ground-truth poses and depth for initialization. RAUM estimates both during flight. The ± values give the sample standard deviation across three pass means.

[Per-flight scores](https://github.com/StevenKuang/ActiveBench/blob/main/results/README.md) · [Metrics and inputs](https://github.com/StevenKuang/ActiveBench/blob/main/docs/BENCHMARK.md) · [Backend checks](docs/BACKENDS.md)

## Citation

```bibtex
@article{kuang2026activebench,
  title   = {ActiveBench: Benchmarking Indoor Active Reconstruction in a World That Does Not Wait},
  author  = {Kuang, Liming and Velikova, Yordanka and Collorone, Luca and
            Moreau, Arthur and P{\'e}rez-Pellitero, Eduardo and Busam, Benjamin},
  journal = {arXiv preprint arXiv:2612.04350},
  year    = {2026}
}
```

## License and acknowledgements

The code written for RAUM is released under the [MIT license](LICENSE). RAUM's native estimator builds on
[VIGS-SLAM](https://github.com/cvg/VIGS-SLAM), [DROID-W](https://github.com/MoyangLi00/DROID-W) and
[DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM). Its planner builds on [R3CON](https://github.com/jkff00/R3CON).
Third-party code and model weights retain their own [licenses and terms](THIRD_PARTY.md).
