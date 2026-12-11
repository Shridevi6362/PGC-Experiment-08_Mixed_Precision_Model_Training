# Experiment 08: Mixed Precision Model Training

**Institution:** KLE Technological University  
**Platform:** Single-GPU Workstation (NVIDIA GPU with CUDA)  
**Tools:** Python, PyTorch (CUDA), torchvision, matplotlib, `nvidia-smi`  
**Dataset:** CIFAR-10  

---

## 1. Aim
Train a convolutional neural network on a single NVIDIA GPU in standard **FP32** precision and with **Automatic Mixed Precision (AMP)**, then sweep batch sizes (`32`, `64`, `128`, `256`) to evaluate the trade-offs in **training time per epoch**, **peak GPU memory usage**, and **classification accuracy**.

---

## 2. Repository Structure

| File / Folder | Description |
| :--- | :--- |
| `step0_check.py` | Verifies PyTorch CUDA availability, GPU model, VRAM, and Tensor Core support. |
| `lab_common.py` | Loads CIFAR-10 onto GPU memory, defines the 4-layer CNN (`Net`), and runs training/evaluation loops. |
| `step2_fp32.py` | Runs baseline FP32 training at batch size `128`. |
| `step3_amp.py` | Runs Automatic Mixed Precision (`torch.autocast` + `GradScaler`) training at batch size `128`. |
| `step4_batch_sweep.py` | Sweeps batch sizes (`32`, `64`, `128`, `256`) with AMP. |
| `step5_report.py` | Generates summary metrics and comparison plots from `results.csv`. |
| `results.csv` | Recorded metrics (epoch time, total time, accuracy, peak VRAM) across all runs. |
| `fp32_vs_amp.png` | Comparison plot of FP32 vs. AMP performance at batch size `128`. |
| `amp_batch_sweep.png` | Comparison plot across AMP batch sizes (`32` to `256`). |
| `screensht/` | Terminal and GPU execution screenshots captured during training. |

---

## 3. Experimental Results

### Table 1: System Details
| Item | Value |
| :--- | :--- |
| **GPU Name** | `NVIDIA RTX 4500 Ada Generation` |
| **GPU Memory (GB)** | `24.0 GB` (`24570 MiB`) |
| **Compute Capability** | `8.9` (Ada Lovelace) |
| **Tensor Cores Available?** | `Yes` (4th-Gen Tensor Cores) |
| **CUDA / Driver Version** | `CUDA 13.3` / `Driver 610.47` |
| **Dataset Used** | `CIFAR-10` |

### Table 2: FP32 vs. Mixed Precision (Batch Size 128)
| Metric | FP32 | AMP (Step 3) | AMP (Sweep) | Change (AMP vs. FP32) |
| :--- | :--- | :--- | :--- | :--- |
| **Average Time per Epoch (s)** | `4.09 s` | `2.30 s` | `2.33 s` | **-43.8%** (`1.78x` faster) |
| **Total Training Time (s)** | `21.02 s` | `12.17 s` | `11.92 s` | **-42.1%** |
| **Final Test Accuracy (%)** | `65.90%` | `63.64%` | `64.19%` | `-1.71` to `-2.26` pts |
| **Peak GPU Memory (MB)** | `2555 MB` | `4535 MB`* | `883 MB` | **-65.4%** (clean cache run) |
| **Speed-Up (`FP32 time / AMP time`)** | — | — | — | **`1.78x`** |

*\*Note: During the initial `step3_amp.py` run, cached memory allocations reported `4535 MB`; in the subsequent clean batch-sweep run at batch size `128`, AMP peak memory dropped to `883 MB` (a `65.4%` reduction compared to FP32's `2555 MB`).*

### Table 3: Batch Size Sweep Results (`results.csv`)
| Mode | Batch Size | Epochs | Avg Epoch Time (s) | Total Time (s) | Final Test Accuracy (%) | Peak GPU Memory (MB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FP32** | `128` | `5` | `4.09` | `21.02` | `65.90%` | `2555` |
| **AMP** | `32` | `5` | `3.61` | `18.42` | `76.50%` | `4534`* |
| **AMP** | `64` | `5` | `2.41` | `12.04` | `75.15%` | `769` |
| **AMP** | `128` | `5` | `2.33` | `11.92` | `64.19%` | `883` |
| **AMP** | `256` | `5` | `2.58` | `13.18` | `60.77%` | `1494` |

### Table 4: Memory Scaling Across Clean AMP Sweep Runs
| Batch Size | Peak GPU Memory (MB) | Avg Epoch Time (s) | Final Test Accuracy (%) |
| :--- | :--- | :--- | :--- |
| **64** | `769 MB` | `2.41 s` | `75.15%` |
| **128** | `883 MB` | `2.33 s` | `64.19%` |
| **256** | `1494 MB` | `2.58 s` | `60.77%` |

---

## 4. Visual Comparison

### FP32 vs. AMP Comparison
![FP32 vs AMP](fp32_vs_amp.png)

### Batch Size Sweep
![AMP Batch Sweep](amp_batch_sweep.png)

### Execution & Output Screenshots

#### FP32 Baseline & AMP Sweep (`32`–`64`)
![Screenshot 1](screensht/Screenshot%202026-11-30%20125338.png)
![Screenshot 2](screensht/Screenshot%202026-11-30%20125354.png)

#### AMP Sweep (`128`–`256`) & Report Generation
![Screenshot 3](screensht/Screenshot%202026-11-30%20125404.png)
![Screenshot 4](screensht/Screenshot%202026-11-30%20125410.png)

---

## 5. Discussion Questions

1. **Which gave the bigger benefit on your GPU: mixed precision or increasing the batch size?**  
   **Mixed precision (AMP)** provided the largest single speed-up, cutting average epoch time at batch size `128` from `4.09 s` (FP32) down to `2.30 s` (`1.78x` faster). Within AMP, increasing the batch size from `32` (`3.61 s/epoch`) to `128` (`2.33 s/epoch`) also significantly improved throughput before leveling off at batch size `256` (`2.58 s/epoch`).

2. **Why did accuracy stay comparable even though many calculations were done in FP16?**  
   PyTorch's `torch.autocast` keeps master weights, batch normalization layers, and loss calculations in full `FP32` precision while casting compute-heavy convolutions and matrix multiplications to `FP16`, preventing precision loss from destabilizing training. (Smaller batch sizes like `32` and `64` achieved `76.50%` and `75.15%` in 5 epochs due to performing more optimizer updates per epoch.)

3. **What is the job of `GradScaler`? What could go wrong in FP16 training without it?**  
   Because `FP16` has a narrow dynamic range, small gradients during backpropagation can round down to zero (**gradient underflow**). `GradScaler` multiplies the loss by a large scale factor before `.backward()` so gradients remain representable in `FP16`, then unscales them back to `FP32` before the optimizer updates the weights.

4. **Why does a very small batch size (32) use the GPU poorly compared to 128?**  
   A batch size of `32` requires `1,563` iterations per epoch on CIFAR-10 (`50,000` images) and does not provide enough parallel matrix operations per step to fully saturate the GPU's Tensor Cores, resulting in higher per-epoch overhead (`3.61 s` vs. `2.33 s` at batch size `128`).

5. **If you rent a cloud GPU that costs a fixed amount per hour, how would the results of this experiment reduce your cost?**  
   Switching from FP32 (`21.02 s`) to AMP (`11.92 s`) cuts total training time—and therefore billed cloud GPU hours—by **~43%**, while reducing peak VRAM from `2555 MB` to `883 MB` allows fitting larger models or renting a lower-cost GPU tier with less memory.

---

## 6. Conclusion
Automatic Mixed Precision (AMP) accelerated per-epoch training by **`1.78x`** (reducing average epoch time from `4.09 s` to `2.30 s`) and reduced clean peak GPU memory usage from `2555 MB` to `883 MB` (`-65.4%`) at batch size `128`. Across the AMP batch size sweep (`32` to `256`), batch size `128` achieved the fastest per-epoch runtime (`2.33 s`), while batch size `64` offered the strongest balance of fast training (`2.41 s/epoch`), lowest peak memory (`769 MB`), and high 5-epoch test accuracy (`75.15%`).
