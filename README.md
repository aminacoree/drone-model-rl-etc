# Trail RGB-D research kit

An offline research prototype for following forest trails with RGB-D perception. The pipeline uses an RGB U-Net for semantic segmentation, projects the probabilities with registered depth into a local bird’s-eye-view (BEV) grid, and compares a heuristic controller with PPO in an analytic simulator.

![Offline sample showing RGB with a trail-probability overlay, in-range depth, and the bird’s-eye-view grid](data/live/sample_bench/preview.png)

*One synthetic RGB-D frame processed by the RealSense bench entry point in sample mode.*

## Run locally

Use Python 3.11 or 3.12 and `uv`. Run the commands from the repository root. The original segmentation run recorded PyTorch 2.11.0+cu128 on an NVIDIA RTX 5080. The PPO smoke run used the CPU.

```sh
uv sync
uv run python smoke_test.py
uv run jupyter lab
```

Start with [setup and storage](notebooks/00_setup_storage.ipynb). Notebooks `01` and `02` cover acquisition and real-data preparation, `03`–`05` cover paired synthetic views, segmentation and geometry, and `06`–`08` cover PPO, frozen-perception adaptation and ONNX export. The [executed notebooks](executed/) retain recorded outputs. Set `TRAIL_DATA` to a scratch directory before launching Jupyter to keep reruns separate from the tracked artifacts. The CLI evaluation and replay scripts read checkpoints from `data/checkpoints/`.

```sh
uv run python evaluate_policies.py nominal --episodes 2 --workers 1 --output data/local_nominal.json
```

PyTorch trains the segmentation model. NumPy and OpenCV handle rendering, image registration and projection. Gymnasium and Stable-Baselines3 provide the simulator interface and PPO. ONNX Runtime checks exported model outputs against PyTorch. The optional RealSense path uses `pyrealsense2` for a connected D435i or a `.bag` recording. A [Podman container recipe](Containerfile) targets Linux with NVIDIA GPU support.

## Intermediate results

| Stage | Recorded result |
| --- | --- |
| Synthetic RGB-D | The small renderer run produced 96 front/bottom pairs at 640 × 384. The [sample pair](examples/sample/) includes RGB, 16-bit axial depth in millimetres, class masks and calibrated metadata for the synthetic cameras. The [geometry run](executed/05_geometry.ipynb) produced a 6 × 48 × 48 BEV tensor. |
| Synthetic segmentation | The 25-epoch [training run](executed/04_train_segmentation.ipynb) recorded trail IoU **0.615** and mean IoU **0.158** on its synthetic test split. The selected weights are in [checkpoints](data/checkpoints/). |
| Freiburg transfer | On 136 official test images, trail IoU increased from **0.121** to **0.828** after 25 epochs of RGB fine-tuning. Mean IoU increased from **0.025** to **0.686**. Obstacle IoU was **0.000**. The grayscale depth estimates were catalogued for pairing. Training used RGB and masks. [Metrics](data/freiburg/metrics.json), [retraining notebook](executed/freiburg_retrain.ipynb) |
| RGB degradation | On the same Freiburg test set, trail IoU was **0.797** at half resolution and **0.629** at quarter resolution with added blur and noise. [Per-class results](data/freiburg/rgb_degradation.json) |
| Export | The [export run](executed/08_export.ipynb) recorded PyTorch and ONNX Runtime parity for segmentation and the policy actor with test inputs. The [ONNX files](data/checkpoints/) are included. |
| Offline camera bench | The [preview and telemetry](data/live/sample_bench/) cover one synthetic sample frame. It took 167.85 ms to process, with 24.34% of depth pixels in range. A physical camera run is unverified. |

### Simulator evaluation

The extended evaluations used matched seeds and a 480-step horizon. The modified case used different simulated dynamics and the frozen synthetic segmentation model. The earlier [short nominal](data/rl_evaluation_nominal.json) and [short modified](data/rl_evaluation_modified.json) runs are also retained.

| Extended evaluation | Controller | Successes | Collisions |
| --- | --- | ---: | ---: |
| [Nominal](data/replays/nominal_100.json) | Heuristic | 41 / 100 | 29 / 100 |
| Nominal | PPO | 0 / 100 | 81 / 100 |
| [Modified](data/replays/modified_50.json) | Heuristic | 11 / 50 | 11 / 50 |
| Modified | PPO | 0 / 50 | 46 / 50 |
| Modified | Adapted PPO | 0 / 50 | 40 / 50 |

The simulator uses simplified dynamics and obstacle geometry. The project has no PX4 integration or flight validation.

#### Simulator replays

**Nominal PPO (seed 7103)** collided after 9.45 seconds of simulated time. [Telemetry](data/replays/nominal_ppo_7103.csv)

![Nominal PPO replay showing the simulated trail, bird’s-eye view and trajectory up to the collision](data/replays/nominal_ppo_7103.gif)

<details>
<summary>Nominal heuristic (seed 7328) · timed out</summary>

The heuristic reached 26.0 m of forward progress before the 480-step timeout. [Telemetry](data/replays/nominal_heuristic_7328.csv)

![Nominal heuristic replay showing its path through the trail until the episode timed out](data/replays/nominal_heuristic_7328.gif)

</details>

<details>
<summary>Adapted PPO with modified dynamics (seed 7338) · lost trail</summary>

The adapted policy reached 20.3 m of forward progress before losing the trail. [Telemetry](data/replays/modified_adapted_ppo_7338.csv)

![Adapted PPO replay showing the simulated trail and trajectory before the policy lost the trail](data/replays/modified_adapted_ppo_7338.gif)

</details>

## Data and provenance

The source notebooks and checkpoints use registered RGB and metric axial depth for geometry. The included sample masks use IDs `0` other ground, `1` trail, `2` vegetation, `3` obstacle, `4` sky and `255` ignore. [The CSV template](examples/import_template.csv) shows the fields for importing other data. Freiburg Forest was used for the reported real-image segmentation results. TartanAir V2 was also indexed in a [paired-frame manifest](data/tartan/rgb_depth_pairs.csv). [Freiburg Forest dataset and citation](https://deepscene.cs.uni-freiburg.de/#datasets) · [TartanAir V2](https://tartanair.org/)

The Freiburg data and Freiburg-trained weights are external to this export. To rerun the camera bench with the recorded model setup, obtain the dataset under the source terms, run [the retraining notebook](notebooks/freiburg_retrain.ipynb) to create `data/checkpoints/segmentation_freiburg.pt`, and run `uv run python live_perception.py --sample examples/sample/front --out data/live/local_sample`. The dataset authors are Abhinav Valada, Gabriel Oliveira, Thomas Brox and Wolfram Burgard, *Deep Multispectral Semantic Scene Understanding of Forested Environments Using Multimodal Fusion* (ISER, 2016). [Dataset terms and citation](https://deepscene.cs.uni-freiburg.de/#datasets)

The import history reconstructs milestones from workspace file creation and modification times on 2 December 2026 (UTC+05:00). The first snapshot shares its extraction timestamp. Later milestones use the latest recorded timestamp for the relevant files, and this README is dated at import. Local filesystem paths were removed from notebook output. The recorded runs describe the prototype at each stage.

## Residual RL, depth safety gate and live demo (December 2026)

- `trailkit/follow.py`: geometric trail follower (row runs on the BEV trail channel, polynomial fit, pure pursuit).
- `trailkit/residual.py`: PPO residual on top of the follower (lateral offset, speed scale, yaw). `train_residual.py --safety-obs` trains with the depth safety gate inside the loop. Its points are given to the policy as an extra map channel, and timeouts are penalised.
- `trailkit/safety.py`: depth safety gate. It limits speed to the braking distance over a swept footprint and remembers obstacle points as the drone moves. It forgets a point only after the camera has seen through it.
- `segmentation_public.pt`: U-Net retrained on public trail datasets (`import_public_trails.py`, `train_segmentation.py`).
- `eval_trail.py`, `diag_collisions.py`: evaluation and per-collision analysis. Checkpoints are selected on seeds 7100–7299 and reported on held-out seeds 8000–8199.

Held-out results in the simulator, 200 episodes (`data/trail_eval_*holdout.json`):

| Setup | Success | Collision | Stuck |
|---|---|---|---|
| Residual RL, no gate | 66% | 32% | 2% |
| Residual RL + gate added afterwards | 46% | 4% | 50% |
| Retrained with gate in loop (`residual_policy_safe_best`) | 53% | 4% | 43% |
| Gate as policy input + timeout penalty (`residual_policy_gate_best`) | 65% | 4% | 31% |

These numbers come from the simplified simulator only. The gate has not yet been tested on real RealSense depth outdoors.

Live demo with a RealSense D435i: `./run_demo.sh` on Linux, or `demo.bat realsense --front <serial> --checkpoint data/checkpoints/segmentation_public.pt --residual data/checkpoints/residual_policy_gate_best.onnx` on Windows. Daily reports (in Russian) are in `docs/reports/`.
