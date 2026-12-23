# Resource-Aware Anomaly Detection for Modular Industrial AOI (IRIS 2027)

## Purpose
This repository archives the notebooks, configurations, split/audit scripts, and raw CSV outputs reproducing the controlled software benchmarks (PatchCore-ResNet18 vs. PaDiM-ResNet18 on VisA) reported in our **IRIS 2027** (Shaastra 2027, IIT Madras; Springer LNEE) feasibility study:
*Resource-Aware Anomaly Detection for Modular Industrial AOI: Accuracy–Latency–Memory Benchmarking and Edge Deployment Feasibility*.

See `CITATION.cff` for full author and citation metadata.

## Hardware and Software Environment
- **GPU (PatchCore experiments):** NVIDIA Tesla T4 (15,360 MiB VRAM, Driver 580.82.07, CUDA 13.0) on Google Colab (Linux 6.6.159+, 13.61 GB host RAM).
- **CPU (PaDiM baseline):** Executed in an isolated CPU subprocess (`CUDA_VISIBLE_DEVICES=""`) due to a `CUDA_ERROR_ILLEGAL_ADDRESS` fault in PyTorch 2.14.1+cu130.
- **Software:** Python 3.13.16, PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130, Anomalib 2.7.1, timm 1.0.31, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1 (full details in `env.txt`).

## Repository Layout
All notebooks, configs, helper scripts, and result CSVs live directly in the repository root (flat layout):

- **Notebooks:**
  - `01_run1_visa_12class_patchcore.ipynb`
  - `02_phase3_ablation_padim_thresholding.ipynb`
  - `03_phase4_multiseed_0p5.ipynb`
- **Configs & Metadata:**
  - `run1_12class.yaml`, `exp_ab_coreset_padim.yaml`, `exp_c_thresholding.yaml`, `exp_d_multiseed_0p5.yaml`
  - `experiment_config.json`, `run1_metadata.json`, `env.txt`, `requirements.txt`, `CITATION.cff`, `LICENSE`
- **Scripts:**
  - `make_val_split.py` — reproduces the deterministic 15% normal-only validation split (`seed=42`) and exports exact fit/val image-path lists and a test manifest CSV for `pcb1–pcb4`.
  - `audit_pixel_f1.py` — defines `audit_pixel_metrics()` to compute defective-pixel prevalence `p`, trivial all-anomalous F1, pixel AUROC, pixel AP, pixel F1-max, delta vs. reported pixel F1, and AUPRO (`FPR <= 0.30`) from saved ground-truth masks and anomaly maps.
- **Benchmark & Audit CSVs:**
  - `run1_visa_patchcore_auroc.csv`, `run1_visa_patchcore_timing.csv`, `run1_visa_fp32_vs_fp16.csv`
  - `coreset_ablation.csv`, `baseline_results.csv`, `padim_cpu_results.csv`
  - `latency_results.csv`, `resource_usage.csv`, `operational_metrics.csv`
  - `multiseed_0p5_results.csv`, `multiseed_0p5_summary.csv`
  - `pcb1_to_pcb4_inbank_p95_p99.csv`
  - `dataset_audit.csv` — train/test normal & anomalous counts, raw image resolutions, and mask availability for VisA `pcb1–pcb4`.
  - `pcb1_discrepancy_audit.csv` — `pcb1` image-level AUROC verification comparing `Engine.test() FP32` (91.83%), `Same-checkpoint sklearn FP32` (91.83%), and `Same-checkpoint sklearn FP16` (91.73%).

## How to Run Each Experiment
1. Install dependencies: `pip install -r requirements.txt` (match the CUDA 13.0 wheel index for PyTorch on GPU).
2. Download VisA (CC BY 4.0) from AWS Open Data (`https://registry.opendata.aws/visa/`, `s3://amazon-visual-anomaly/VisA_20220922.tar`) or let Anomalib's `Visa(root="./datasets/visa", ...)` fetch it automatically.
3. **Optional — Regenerate deterministic `pcb1–pcb4` split lists:**
   ```bash
   python make_val_split.py --visa-root ./datasets/visa --out-dir ./splits --seed 42 --val-fraction 0.15
   ```
   *(Note: the file's docstring mentions `python scripts/make_val_split.py`, but the script is located at the repo root as `make_val_split.py`.)*
4. **Run 1 (12-Class VisA Reference):** Run `01_run1_visa_12class_patchcore.ipynb` (`coreset=0.01`, global `seed=42`, `k=9`, `224x224`, `batch_size=32`).
5. **Exp A (PaDiM Baseline), Exp B (Coreset Ablation & Staged Latency), & Exp C (In-Bank Normal Thresholding Audit):** Run `02_phase3_ablation_padim_thresholding.ipynb` (`pcb1–pcb4`, ratios `{0.001, 0.005, 0.01, 0.05}`, per-class `seed=42`, `100` warm-up + `1,000` timed batch-1 frames; run PaDiM on CPU via `CUDA_VISIBLE_DEVICES=""`).
6. **Exp D (5-Seed Reliability at 0.5% Coreset):** Run `03_phase4_multiseed_0p5.ipynb` (`pcb1–pcb4`, `coreset=0.005`, seeds `{42, 123, 2026, 7, 99}`, `50` warm-up + `300` timed batch-1 frames on `pcb1`).

## Expected Output Files
All raw outputs from our paper runs are committed at the repository root:
- `run1_visa_patchcore_auroc.csv`, `run1_visa_patchcore_timing.csv`, `run1_visa_fp32_vs_fp16.csv`
- `coreset_ablation.csv`, `baseline_results.csv`, `padim_cpu_results.csv`
- `latency_results.csv`, `resource_usage.csv`, `operational_metrics.csv`
- `multiseed_0p5_results.csv`, `multiseed_0p5_summary.csv`
- `pcb1_to_pcb4_inbank_p95_p99.csv`
- `dataset_audit.csv`, `pcb1_discrepancy_audit.csv`

## What is NOT Included
- **VisA image data:** Not redistributed; download directly under CC BY 4.0 from `https://registry.opendata.aws/visa/`.
- **Physical edge-hardware or conveyor measurements:** No Raspberry Pi 5 + Hailo-8, Jetson Orin Nano Super, PLC I/O, strobe, or physical line benchmarks are included; all edge hardware mappings in the paper are analytical/proposed (L1 only).
- **Trained model checkpoints:** Excluded due to file size; all results can be regenerated from the notebooks and seeds provided.
