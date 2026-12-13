# CIFAR-10 CNN Training: FP32 vs. Automatic Mixed Precision (AMP) Benchmark

This project benchmarks the training speed, test accuracy, and peak GPU memory consumption of a Convolutional Neural Network (`SimpleCNN`) trained on the **CIFAR-10** dataset using standard **FP32 (Single Precision)** versus **PyTorch Automatic Mixed Precision (AMP / FP16)** across multiple batch sizes.

---

## 📁 Project Structure & Execution Order

Run the scripts in the following order to reproduce the experiment:

1. **`lab_common.py`** — Shared module defining the `SimpleCNN` model architecture, CIFAR-10 dataset loaders with standard normalization, and the `train_model()` loop supporting `torch.amp.autocast` and `GradScaler`.
2. **`fp32_baseline.py`** — Runs a single baseline training session using standard FP32 precision (`batch_size=128`, `epochs=5`, `lr=0.001`) and reports training time, test accuracy, and peak CUDA memory.
3. **`amp_training.py`** — Runs the identical configuration (`batch_size=128`, `epochs=5`, `lr=0.001`) with PyTorch AMP (`FP16`) enabled to compare single-run performance against the FP32 baseline.
4. **`batch_sweep.py`** — Automates a grid benchmark across batch sizes **`[32, 64, 128, 256]`** for both **FP32** and **AMP**, clearing CUDA cache between runs and exporting all metrics to `results.csv`.
5. **`plot_results.py`** — Reads `results.csv` and generates side-by-side comparison plots (`comparison.png` / `Figure_1.png`) for training time, test accuracy, and peak GPU memory.

---

## 🧪 Experiment Setup

* **Dataset:** CIFAR-10 (`50,000` training images, `10,000` test images across `10` classes)
* **Model Architecture (`SimpleCNN`):**
  * **Feature Extractor:** Two `Conv2d` blocks (`3 -> 32 -> 64` channels, `3x3` kernels, `padding=1`) with `ReLU` activations and `2x2` `MaxPool2d` layers.
  * **Classifier:** `Flatten` $\rightarrow$ `Linear(4096, 128)` $\rightarrow$ `ReLU` $\rightarrow$ `Linear(128, 10)`.
* **Optimizer & Loss:** `Adam` (`lr = 0.001`) with `CrossEntropyLoss` trained for `5` epochs per run.
* **Mixed Precision:** `torch.autocast(device_type="cuda", dtype=torch.float16)` paired with `torch.amp.GradScaler("cuda")`.

---

## 📊 Visual Results

### Performance & Memory Comparison (`comparison.png`)
![FP32 vs AMP Comparison](comparison.png)

### Detailed Plot View (`Figure_1.png`)
![FP32 vs AMP Detailed Figure](Figure_1.png)

---

## 🔍 Key Observations

* **Peak GPU Memory Reduction:** AMP significantly reduces peak VRAM usage across all batch sizes—cutting peak memory roughly in half at `batch_size=128` (`~127 MB` in FP32 vs. `~61 MB` in AMP) and saving over `40 MB` at `batch_size=256` (`~136 MB` vs. `~93 MB`).
* **Training Time Scaling:** Training time decreases rapidly as batch size increases from `32` to `128` due to better GPU parallelization. For lightweight models like `SimpleCNN`, AMP has minor `GradScaler` overhead at very small batch sizes (`32`, `64`) and reaches parity with FP32 around `batch_size=128` (`~27.6` seconds).
* **Test Accuracy:** Both precisions achieve `~70%–73%` test accuracy within 5 epochs. Larger batch sizes (`256`) show slightly lower accuracy under a fixed 5-epoch budget due to fewer optimizer updates per epoch.

---

## 🚀 How to Run

1. Install required packages:
   ```bash
   pip install torch torchvision matplotlib
   ```
2. Run the individual experiments or the full batch sweep:
   ```bash
   python fp32_baseline.py
   python amp_training.py
   python batch_sweep.py
   python plot_results.py
   ```