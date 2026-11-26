# Resource-Aware Anomaly Detection for Modular Industrial AOI (IRIS 2027)

## Purpose
This repository archives the notebooks, configurations, split scripts, and raw CSV outputs reproducing the controlled software benchmarks (PatchCore-ResNet18 vs. PaDiM-ResNet18 on VisA) reported in our IRIS 2027 (Shaastra 2027, IIT Madras; Springer LNEE) feasibility study:
*Resource-Aware Anomaly Detection for Modular Industrial AOI: Accuracy–Latency–Memory Benchmarking and Edge Deployment Feasibility*.

## Hardware and Software Environment
- **GPU (PatchCore experiments):** NVIDIA Tesla T4 (15,360 MiB VRAM, Driver 580.82.07, CUDA 13.0) on Google Colab (Linux 6.6.159+, 13.61 GB host RAM).
- **CPU (PaDiM baseline):** Executed in an isolated CPU subprocess (`CUDA_VISIBLE_DEVICES=""`) due to a `CUDA_ERROR_ILLEGAL_ADDRESS` fault in PyTorch 2.14.1+cu130.
- **Software:** Python 3.13.16, PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130, Anomalib 2.7.1, timm 1.0.31, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1 (full details in `env.txt`).

## How to Run Each Experiment
1. Install dependencies: `pip install -r requirements.txt` (match the CUDA 13.0 wheel index for PyTorch on GPU).
2. Download VisA (CC BY 4.0) from AWS Open Data (`https://registry.opendata.aws/visa/`, `s3://amazon-visual-anomaly/VisA_20220922.tar`) or let Anomalib's `Visa(root="./datasets/visa", ...)` fetch it automatically.
3. **Run 1 (12-Class VisA Reference):** Run `notebooks/01_run1_visa_12class_patchcore.ipynb` (`coreset=0.01`, global `seed=42`, `k=9`, `224x224`, `batch_size=32`).
4. **Exp A (PaDiM Baseline), Exp B (Coreset Ablation & Staged Latency), & Exp C (In-Bank Normal Thresholding Audit):** Run `notebooks/02_phase3_ablation_padim_thresholding.ipynb` (`pcb1–pcb4`, ratios `{0.001, 0.005, 0.01, 0.05}`, per-class `seed=42`, `100` warm-up + `1,000` timed batch-1 frames; run PaDiM on CPU via `CUDA_VISIBLE_DEVICES=""`).
5. **Exp D (5-Seed Reliability at 0.5% Coreset):** Run `notebooks/03_phase4_multiseed_0p5.ipynb` (`pcb1–pcb4`, `coreset=0.005`, seeds `{42, 123, 2026, 7, 99}`, `50` warm-up + `300` timed batch-1 frames on `pcb1`).

## Expected Output Files
All raw outputs from our paper runs are included under `results/` and `thresholds/`:
- `results/run1_visa_patchcore_auroc.csv`, `results/run1_visa_patchcore_timing.csv`, `results/run1_visa_fp32_vs_fp16.csv`
- `results/coreset_ablation.csv`, `results/baseline_results.csv`, `results/padim_cpu_results.csv`
- `results/latency_results.csv`, `results/resource_usage.csv`, `results/operational_metrics.csv`
- `results/multiseed_0p5_results.csv`, `results/multiseed_0p5_summary.csv`
- `thresholds/pcb1_to_pcb4_inbank_p95_p99.csv`

## What is NOT Included
- **VisA image data:** Not redistributed; download directly under CC BY 4.0 from `https://registry.opendata.aws/visa/`.
- **Physical edge-hardware or conveyor measurements:** No Raspberry Pi 5 + Hailo-8, Jetson Orin Nano Super, PLC I/O, strobe, or physical line benchmarks are included; all edge hardware mappings in the paper are analytical/proposed (L1 only).
- **Trained model checkpoints:** Excluded due to file size; all results can be regenerated from the notebooks and seeds provided.
