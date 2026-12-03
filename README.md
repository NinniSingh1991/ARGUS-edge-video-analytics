# ARGUS: result-producing code

This repository holds only the scripts that produce the results reported in the paper, together with the modules they
import. Paper-building, figure and plotting scripts are not included.

## Layout

```
src/                         measurement and evaluation code (CPU, laptop)
run_gpu.py                   runs the src/ measurement scripts on a CUDA device (NVIDIA T4)
measure_platform_gpu.py      latency and energy of every configuration on the GPU tier
```

## Script → result

| Script | Result file(s) in `results/` | Paper |
|---|---|---|
| `src/fetch_workloads.py` | `data/<workload>/index.json` and frames: the 200-frame samples of VisDrone, KITTI and MOT17 (COCO is sampled by `measure_rcm.py`) | Table S3 |
| `src/measure_rcm3.py` | `rcm3_<workload>_pgd6.jsonl`, `rcm3_<workload>_strong.jsonl` | Fig. 2, Table S4 |
| `src/measure_adaptive.py` | `rcm3_<workload>_adaptive.jsonl` | Fig. S1, Table S5 |
| `src/build_worst_table.py` | `rcm3_<workload>_worst.jsonl` (worst case over all attacks) | Fig. 2, Table S4 |
| `src/measure_patch.py` | `rcm3_<workload>_patch.jsonl` | R_patch, Table 2 |
| `src/measure_verification.py` | `verification_crypto.json`, `verification_screen_<workload>.jsonl` | Table 2 |
| `src/measure_platform.py` | `platform.jsonl`, `contention.json` | Table S6, Fig. S2 |
| `measure_platform_gpu.py` | `platform_gpu.jsonl`, `contention_gpu.json` | Table S6, Fig. S2 |
| `src/eval_measured.py` | `results_measured_<tag>.json` | Tables 3, S7–S10; Figs. 3, S3, S4 |

Modules imported by these scripts: `measure_rcm.py`, `measure_rcm2.py`, `verification.py` (measurement);
`config.py`, `measured.py`, `argus.py`, `argus_v7.py`, `baselines.py`, `environment.py` (controller and evaluation).

## Commands

Workloads (run once; downloads only the sampled frames):

```
python src/fetch_workloads.py --n 200
```

Measurement (each workload in `coco`, `visdrone`, `kitti`, `mot17`):

```
python src/measure_rcm3.py --workload coco --steps 6
python src/measure_rcm3.py --workload coco --steps 20
python src/measure_rcm3.py --workload coco --n 100 --strong --res high
python src/measure_adaptive.py --workload coco --steps 20 --surrogate diff
python src/measure_patch.py --workload coco
python src/measure_verification.py --crypto
python src/measure_verification.py --workload coco --n 60
python src/build_worst_table.py
python src/measure_platform.py
python src/measure_platform.py --contention
```

GPU runs use the same scripts through the wrapper, for example
`python run_gpu.py rcm3 --workload kitti --threads 2`, `python measure_platform_gpu.py` and `python measure_platform_gpu.py --contention`.

Controller evaluation (ceiling calibrated on `config.CAL_SEEDS`, reported over `config.SEEDS`):

```
ARGUS_RTABLE=worst ARGUS_EDGE=gpu python src/eval_measured.py --slo 400 --interval 500 --streams 8 --tag gpu_worst_s8
ARGUS_RTABLE=worst ARGUS_EDGE=cpu python src/eval_measured.py --slo 400 --interval 500 --streams 2 --tag cpu_worst_s2
ARGUS_RTABLE=worst ARGUS_EDGE=gpu python src/eval_measured.py --slo 1000 --interval 500 --streams 8 --workloads coco --main none --tag sweep_gpu_s8_slo1000
```

The SLO sweep repeats the last command at 200, 300, 400, 600, 800 and 1,000 ms on both edge tiers.

## Requirements

Python 3.12, PyTorch and torchvision (Faster R-CNN MobileNetV3-Large FPN, COCO weights), NumPy, Pillow, cryptography (Ed25519).
The workloads are public datasets (COCO val2017, VisDrone2019-DET val, KITTI object, MOT17Det); the scripts read
the 200-frame samples from `data/<workload>/index.json`. Results are written to `results/`, or to `$ARGUS_RES` if set.
