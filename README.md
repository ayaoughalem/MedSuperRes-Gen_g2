# 🔬 MedSuperRes Gen — Version 3
### Medical Image Super-Resolution ×4 with Residual Deep Learning and Clinical Utility Evaluation

<p align="center">
  <strong>SRNet · SRGAN · Residual Learning · DermaMNIST · HAM10000</strong>
</p>

<p align="center">
  PyTorch · Python · MedMNIST · TorchVision · LPIPS · CUDA
</p>

**MedSuperRes Gen V3** is a deep learning research project dedicated to ×4 super-resolution of dermatological images, reconstructing high-resolution images from low-resolution inputs (32 × 32 → 128 × 128).

The project investigates residual super-resolution networks without Batch Normalization, perceptual and adversarial objectives, lesion-aware data splitting, and the preservation of diagnostic information.

The complete experimental workflow includes local GPU training, automatic checkpoint recovery, multi-variant model comparison, and planned downstream classification, segmentation, and hallucination analysis.

**Local hardware:** NVIDIA GeForce RTX 4060 Laptop GPU.

---

# 📋 Table of Contents

1. [Scientific Overview](#1-scientific-overview)
2. [Research Problem and Questions](#2-research-problem-and-questions)
3. [Global Architecture and Model Variants](#3-global-architecture-and-model-variants)
4. [Models and Loss Functions](#4-models-and-loss-functions)
5. [Dataset and Leakage-Free Splitting](#5-dataset-and-leakage-free-splitting)
6. [Training and Evaluation Methodology](#6-training-and-evaluation-methodology)
7. [Technologies and Libraries](#7-technologies-and-libraries)
8. [Results from Local Execution](#8-results-from-local-execution)
9. [Installation and Local Execution](#9-installation-and-local-execution)
10. [Repository Structure and Artifacts](#10-repository-structure-and-artifacts)
11. [Reproducibility and Limitations](#11-reproducibility-and-limitations)
12. [Future Work](#12-future-work)
13. [Version française](#13-version-française)
14. [License and Disclaimer](#14-license-and-disclaimer)

---

# 1. Scientific Overview

## 1.1 Project Description

**MedSuperRes Gen — Version 3** is a medical image super-resolution pipeline designed to enhance dermatological images by reconstructing images at four times their original spatial resolution.

The task consists of transforming low-resolution RGB images of 32 × 32 pixels into high-resolution images of 128 × 128 pixels.

Unlike conventional interpolation or purely pixel-wise reconstruction approaches, this project investigates residual neural networks that combine low-frequency information from bicubic interpolation with learned high-frequency residual details.

The project is designed around five main principles:

- **Residual reconstruction:** the final image is obtained by adding a learned residual to the bicubic upscaled input.
- **No Batch Normalization:** generator residual blocks and the discriminator avoid BatchNorm to preserve image reconstruction characteristics.
- **Lesion-aware data splitting:** patient/lesion-related information is considered when constructing corrected train, validation, and test splits.
- **Perceptual and adversarial learning:** VGG19 perceptual features, PatchGAN discrimination, attention mechanisms, and structural losses are investigated.
- **Clinical utility evaluation:** image quality is considered alongside potential downstream classification and segmentation performance.

## 1.2 Research Objectives

| Evaluation Axis | Metrics / Analysis | Dataset / Model |
|---|---|---|
| Reconstruction fidelity | L1, PSNR, SSIM | DermaMNIST |
| Perceptual quality | LPIPS (AlexNet), bootstrap confidence intervals | DermaMNIST |
| Diagnostic utility | Multiclass classification | ResNet-18 |
| Anatomical preservation | Dice score, when masks are available | HAM10000 segmentation |
| Reliability | Multi-seed evaluation and hallucination analysis | Lesion-level comparisons |

The central objective is not simply to produce visually sharper images. It is to investigate whether reconstructed images preserve useful structural and diagnostic information without introducing misleading details.

## 1.3 Main Contributions

The main methodological contributions are:

1. **Lesion-aware data partitioning:** explicit verification of lesion identifiers across train, validation, and test sets.
2. **Residual SRNet architecture:** an identity-residual initialization that makes the initial generator output equivalent to bicubic interpolation.
3. **BatchNorm-free reconstruction:** residual blocks without BatchNorm and a spectral-normalized PatchGAN discriminator.
4. **Automatic loss balancing:** perceptual and adversarial loss weights estimated from the A0 baseline.
5. **Perceptual and structural supervision:** VGG19 feature losses, Sobel edge losses, and differentiable SSIM.
6. **Checkpoint resilience:** atomic saving and automatic recovery from interrupted local training.
7. **Multi-dimensional evaluation:** reconstruction quality, perceptual similarity, classification, segmentation, and potential hallucination analysis.

---

# 2. Research Problem and Questions

## 2.1 Main Research Problem

How can dermatological images at 128 × 128 resolution be reconstructed from 32 × 32 inputs while avoiding excessive smoothing caused by pure L1 reconstruction and undesirable artifacts introduced by adversarial or perceptual objectives?

A second challenge is ensuring that lesions do not appear simultaneously in training, validation, and test partitions, while studying the stability of the results across multiple random seeds.

## 2.2 Research Questions

| Research Question | Description |
|---|---|
| **RQ1** | Does a residual baseline generator A0, trained with L1 loss for 100 epochs and cosine learning-rate scheduling, consistently outperform bicubic interpolation on validation data? |
| **RQ2** | How do VGG19 perceptual loss, adversarial learning with a spectral-normalized PatchGAN discriminator, channel attention, and Sobel/SSIM structural losses influence the PSNR–LPIPS trade-off? |
| **RQ3** | To what extent do super-resolved images preserve diagnostic separability, lesion boundaries, and structural consistency across different random seeds? |

## 2.3 Experimental Variants

The experimental framework includes:

- **A0:** residual SRNet baseline trained with L1 loss.
- **A:** perceptual and adversarial training.
- **A_noGAN:** perceptual training without adversarial loss.
- **B:** attention-enhanced residual generator.
- **C:** structural supervision with additional edge-oriented constraints.

The precise variant configuration and loss composition are defined in the model and training sections of the notebook.

---

# 3. Global Architecture and Model Variants

The experimental workflow begins with a residual baseline A0, followed by several enhanced training variants.

All variants use the same general ×4 reconstruction objective.

## 3.1 Global Pipeline

```text
                  DERMATOLOGICAL IMAGE DATA
                            |
                            v
                   DermaMNIST (128 x 128)
                            |
                            v
                CORRECTED LESION-AWARE SPLIT
                            |
               +------------+------------+
               |            |            |
               v            v            v
             TRAIN         VAL          TEST
               |
               v
       LR IMAGE GENERATION (32 x 32)
               |
       +-------+--------+
       |                |
       v                v
   Bicubic LR       Blur + Noise LR
       |                |
       +-------+--------+
               |
               v
          RESIDUAL SRNet
               |
       +-------+-------+-------+
       |       |       |       |
       v       v       v       v
       A0      A   A_noGAN     B / C
       |       |       |       |
       +-------+-------+-------+
               |
               v
        128 x 128 RECONSTRUCTION
               |
       +-------+--------+---------+
       |                |         |
       v                v         v
   PSNR / SSIM       LPIPS    Structural Analysis
       |
       v
   ADVANCED EVALUATION
       |
       +--> ResNet-18 Classification
       +--> HAM10000 Segmentation
       +--> Hallucination Analysis
       +--> Multi-seed Stability
```

## 3.2 Experimental Execution Status

| Component | Method | Status |
|---|---|---|
| Data preparation | DermaMNIST-C corrected | Executed |
| Leakage verification | Lesion ID intersection | Executed: zero shared lesion IDs |
| A0 baseline | Residual SRNet + L1 | Executed: 100 epochs |
| A | Perceptual + adversarial training | Executed: 30 epochs |
| A_noGAN | Perceptual training without GAN | Executed: 30 epochs |
| B | Attention-based SRNet | Executed: 30 epochs |
| C | Structural variant | Executed: 30 epochs |
| Test-set evaluation | PSNR, SSIM, LPIPS | Not present in the supplied notebook outputs |
| ResNet-18 evaluation | Downstream classification | Evaluation cells defined; results not yet available |
| HAM10000 segmentation | Dice | Optional evaluation; results not yet available |
| Multi-seed analysis | SEED 42, 43, 44, etc. | Planned |
| Hallucination analysis | Lesion-level analysis | Planned |

The reported training results correspond to the local `corrected_seed42` experiment.

---

# 4. Models and Loss Functions

## 4.1 Generator Architecture — SRNet

The generator is implemented in `medsr_models.py`.

Its purpose is to reconstruct high-resolution images while maintaining the original low-frequency information provided by bicubic interpolation.

### Residual Reconstruction

The generator follows:

\[
SR(x_{LR}) =
Bicubic(x_{LR}) + R_{\theta}(x_{LR})
\]

where:

- \(x_{LR}\) is the low-resolution input.
- \(Bicubic(x_{LR})\) is the bicubic upscaled reference.
- \(R_{\theta}\) is the residual predicted by SRNet.

The reconstruction is therefore based on a stable interpolation baseline combined with learned residual information.

### Architecture Specifications

| Component | Specification |
|---|---|
| Class | `SRNet` |
| Input | `(B, 3, 32, 32)` |
| Output | `(B, 3, 128, 128)` |
| Base channels | 64 |
| Initial head | 9 × 9 convolution + PReLU |
| Residual blocks | 8 |
| Residual block | Conv2D + PReLU + Conv2D |
| Normalization | No BatchNorm |
| Attention | Optional channel attention |
| Upsampling | Two PixelShuffle ×2 stages |
| Final layer | 9 × 9 convolution |
| Final activation | Clamping to [0, 1] during evaluation |

### Identity-Residual Initialization

An important characteristic of SRNet is that its reconstruction head is initialized with zeros:

```python
nn.init.zeros_(self.tail.weight)
nn.init.zeros_(self.tail.bias)
```

This means that the initial residual is zero, so the initial generator output corresponds exactly to bicubic upsampling.

This initialization provides a stable starting point for super-resolution training.

## 4.2 Residual Blocks

Each residual block contains:

```text
Input
  |
  v
Conv2D
  |
  v
PReLU
  |
  v
Conv2D
  |
  v
Residual Addition
  |
  v
Output
```

No BatchNorm is applied within the residual blocks.

## 4.3 Attention Mechanism — Variant B

The attention-enabled variant introduces channel attention using a squeeze-and-excitation-style mechanism.

Main components:

- Adaptive average pooling.
- Channel reduction using a 1 × 1 convolution.
- ReLU activation.
- Channel reconstruction using another 1 × 1 convolution.
- Sigmoid activation.
- Channel-wise feature recalibration.

The final attention layer uses zero-initialized weights and a bias initialized to 4.0, according to the implemented configuration.

## 4.4 Upsampling Architecture

The ×4 upsampling operation uses two PixelShuffle stages.

Each stage consists of:

```text
Conv2D(c, 4c, kernel_size=3)
          |
          v
     PixelShuffle(2)
          |
          v
        PReLU
```

The spatial resolution increases as follows:

\[
32 \times 32
\rightarrow 64 \times 64
\rightarrow 128 \times 128
\]

## 4.5 Number of Parameters

| Model | Parameters |
|---|---:|
| SRNet without attention | 954,382 |
| SRNet with attention | 963,150 |
| Spectral-normalized PatchGAN discriminator | 2,764,737 |

These values correspond to the supplied model configuration.

## 4.6 Discriminator — SNPatchDiscriminator

The adversarial discriminator follows a PatchGAN architecture with spectral normalization.

| Component | Configuration |
|---|---|
| Architecture | PatchGAN |
| Base channels | 64 |
| Convolution kernel | 4 × 4 |
| Strides | 2, 2, 2, 1, 1 |
| Normalization | Spectral normalization |
| Activation | LeakyReLU(0.2) |
| BatchNorm | Not used |
| Input range | [-1, 1] |

Input images are transformed using:

\[
x' = 2x - 1
\]

to convert values from [0, 1] to [-1, 1].

## 4.7 Loss Functions

The training framework investigates complementary loss functions.

### L1 Reconstruction Loss

\[
\mathcal{L}_{L1} =
\frac{1}{N} \sum_i
|\hat{x}_i-x_i|
\]

The baseline A0 is optimized using L1 reconstruction loss.

### VGG19 Perceptual Loss

The perceptual loss compares intermediate representations extracted from a pretrained VGG19 network.

Configuration:

- `VGG19_Weights.IMAGENET1K_V1`.
- Feature extraction around `conv4_4`, before activation.
- Frozen pretrained weights.
- L1 distance between feature maps.
- ImageNet normalization.

\[
\mathcal{L}_{perc} =
\|\phi(\hat{x})-\phi(x)\|_1
\]

where \(\phi\) denotes the selected VGG19 feature extractor.

### Sobel Edge Loss

The edge loss compares gradient magnitudes calculated using normalized Sobel operators.

\[
\mathcal{L}_{edge} =
\frac{1}{N}
\left\|
|\nabla \hat{x}|-|\nabla x|
\right\|_1
\]

Sobel filters are applied channel-wise, with normalization by 8.

### Differentiable SSIM

A differentiable SSIM implementation uses:

- 11 × 11 local pooling windows.
- Average pooling.
- \(C_1=0.01^2\).
- \(C_2=0.03^2\).

### Adversarial Loss

Adversarial learning uses the spectral-normalized PatchGAN discriminator to encourage perceptually plausible high-frequency reconstruction.

The relative contribution of perceptual and adversarial terms is automatically determined from A0 reference measurements.

### Automatic Loss Weighting

The notebook uses:

| Parameter | Value |
|---|---:|
| `PERC_SHARE` | 0.5 |
| `ADV_SHARE` | 0.1 |
| `WARMUP_D_ITERS` | 300 |
| `MAX_PSNR_DROP` | 1.5 dB |

The calculated weights are saved in:

```text
gan_lambdas.json
```

### Best Checkpoint Selection

Checkpoint selection prioritizes lower LPIPS while restricting excessive PSNR degradation.

The selection rule is:

\[
PSNR_{candidate}
\geq
PSNR_{reference}-1.5
\]

Among eligible checkpoints, the one with the lowest LPIPS is preferred.

---

# 5. Dataset and Leakage-Free Splitting

## 5.1 Dataset

The project uses DermaMNIST at 128 × 128 resolution, alongside the associated HAM10000 metadata used in the corrected data partitioning procedure.

The dataset contains seven dermatological categories.

### Corrected Split — SEED 42

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Actinic keratoses | 273 | 19 | 35 |
| Basal cell carcinoma | 448 | 22 | 44 |
| Benign keratosis | 944 | 50 | 105 |
| Dermatofibroma | 102 | 5 | 8 |
| Melanoma | 1,021 | 22 | 70 |
| Melanocytic nevi | 5,309 | 448 | 948 |
| Vascular lesions | 118 | 7 | 17 |

## 5.2 Lesion-Level Data Leakage Prevention

A critical part of this version is the corrected lesion-aware splitting strategy.

The notebook verifies that the same `lesion_id` does not appear simultaneously in multiple partitions.

The verification covers:

- Train versus validation.
- Train versus test.
- Validation versus test.

Reported corrected split verification:

| Comparison | Shared lesion IDs |
|---|---:|
| Train / Validation | 0 |
| Train / Test | 0 |
| Validation / Test | 0 |

Label consistency is also checked using the relevant metadata fields, including `DX` and `label`.

The corrected metadata includes:

```text
combined_metadata_corrected-HAM10000_corrected.csv
dermamnist_split_info.csv
HAM10000_metadata.csv
```

These files are downloaded or loaded from the shared local data directory.

## 5.3 Low-Resolution Image Generation

The original high-resolution images are used as HR targets.

The primary degradation produces a 32 × 32 bicubic LR image:

\[
LR=BicubicDownsample(HR)
\]

An additional degraded input can be generated using:

- Gaussian blur with radius 0.6.
- Gaussian noise with standard deviation 0.02.
- Controlled random seeds.

The notebook maintains paired LR and HR examples.

## 5.4 Data Augmentation

Geometric transformations are synchronized between low-resolution and high-resolution images.

| Transformation | Probability / Configuration |
|---|---|
| Horizontal flip | 0.5 |
| Rotation | Random multiples of 90° |
| Paired LR/HR transformation | Enabled |
| Augmentation flag | `AUGMENT = True` |

Synchronized augmentation ensures that LR and HR samples remain spatially aligned.

---

# 6. Training and Evaluation Methodology

## 6.1 Global Training Workflow

The experimental workflow consists of the following stages:

1. Load DermaMNIST and corrected metadata.
2. Verify lesion-level split integrity.
3. Generate paired LR and HR images.
4. Apply synchronized geometric augmentation.
5. Train the A0 baseline.
6. Estimate perceptual and adversarial loss weights.
7. Train variants A, A_noGAN, B, and C.
8. Save best and last checkpoints.
9. Evaluate reconstruction quality.
10. Perform downstream classification, segmentation, and hallucination analysis where the corresponding evaluation cells and data are available.

## 6.2 A0 Baseline Training

| Parameter | Value |
|---|---|
| Model | SRNet without attention |
| Epochs | 100 |
| Batch size | 16 |
| Optimizer | Adam |
| Learning rate | 2 × 10⁻⁴ |
| Scheduler | CosineAnnealingLR |
| Minimum learning rate | 1 × 10⁻⁶ |
| Loss | L1 |
| Data split | corrected |
| Seed | 42 |
| Checkpoints | Best and last |

Checkpoint files:

```text
srresnet_A0_best.pth
A0_last.pth
```

The best checkpoint is selected according to validation PSNR.

## 6.3 GAN Variant Training

Variants A, A_noGAN, B, and C were executed for 30 epochs in the reported local experiment.

| Parameter | Value |
|---|---|
| Epochs | 30 |
| Generator learning rate | 5 × 10⁻⁵ |
| Discriminator learning rate | 1 × 10⁻⁴ |
| Optimizer | Adam |
| Betas | (0.5, 0.999) |
| Real label smoothing | 0.9 |
| Discriminator warmup | 300 iterations |
| Split | corrected |
| Seed | 42 |

## 6.4 Hardware and Software Environment

The supplied local execution reported:

| Component | Configuration |
|---|---|
| Operating system | Windows |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| PyTorch device | CUDA |
| CPU fallback | Supported |
| `CPU_MODE` | False during the reported run |
| MedMNIST | 3.0.2 |
| TorchVision | Installed in the local environment |
| LPIPS | AlexNet |
| Scikit-learn | ROC AUC utilities |

GPU verification:

```python
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
else:
    print("Device: CPU")
```

Reported execution:

```text
Device: cuda
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
CPU_MODE = False
```

The local training environment uses automatic CPU fallback when CUDA is unavailable.

## 6.5 Advanced Evaluation

The notebook defines several additional evaluation procedures.

| Evaluation | Method | Configuration |
|---|---|---|
| Image reconstruction | PSNR / SSIM | Test split |
| Perceptual similarity | LPIPS AlexNet | Test split |
| Confidence intervals | Bootstrap | 1,000 resamples |
| Classification | ResNet-18 | 15 epochs |
| Segmentation | Dice score | 20 epochs |
| Hallucination analysis | Lesion-level comparison | Qualitative and quantitative |
| Multi-seed stability | Repeated experiments | Different random seeds |

**Execution status:** the supplied notebook outputs stop after the training of variant C in cell 9. Therefore, these later evaluation procedures are documented as implemented or planned components, but their numerical results are not reported in this version of the README.

---

# 7. Technologies and Libraries

| Category | Technology | Purpose |
|---|---|---|
| Deep learning | PyTorch | Model definitions, losses, training |
| Computer vision | TorchVision | Pretrained VGG19 and ResNet-18 |
| Medical datasets | MedMNIST | DermaMNIST loading |
| Perceptual evaluation | LPIPS | AlexNet-based perceptual distance |
| Image processing | Pillow | Image loading and transformations |
| Numerical computing | NumPy | Numerical operations |
| Data management | Pandas | Metadata, split analysis, CSV exports |
| Evaluation | Scikit-learn | ROC AUC and evaluation utilities |
| Visualization | Matplotlib | Training curves and comparisons |
| Progress tracking | tqdm | Training progress monitoring |
| GPU acceleration | CUDA | Local GPU training |
| Development | Jupyter Notebook | Experimental workflow |
| Code formatting | Black | Python formatting |

### Main Libraries

```text
torch
torchvision
medmnist==3.0.2
lpips
scikit-learn
numpy
pandas
matplotlib
Pillow
tqdm
jupyterlab
```

---

# 8. Results from Local Execution

## 8.1 A0 Baseline — 100 Epochs

The baseline was trained locally on the NVIDIA GeForce RTX 4060 Laptop GPU.

The reported validation PSNR values are:

| Method | Validation PSNR |
|---|---:|
| Bicubic interpolation | 37.239 dB |
| **A0 residual SRNet** | **38.449 dB** |

A0 achieved an improvement of:

\[
38.449-37.239=1.210\ dB
\]

The reported training L1 decreased from 0.01077 at epoch 1 to 0.00947 at epoch 100.

<ins>Conclusion:</ins> A0 successfully outperformed the bicubic validation baseline in the reported experiment.

## 8.2 GAN Variants — 30 Epochs

The following results come from the local `corrected_seed42` execution.

The reference validation metrics for A0 were:

```text
A0 Validation PSNR: 38.45 dB
A0 Validation LPIPS: 0.1905
```

### Variant A

| Epoch | PSNR | LPIPS | Discriminator AUC |
|---|---:|---:|---:|
| 1 | 38.13 dB | 0.1419 | 0.884 |
| 15 | 37.47 dB | 0.0695 | 0.947 |
| 30 | 37.36 dB | 0.0594 | 0.941 |

Observed behavior:

- Significant reduction in perceptual distance.
- Final PSNR approximately 1.09 dB below A0.
- Improved perceptual similarity at the cost of some pixel-level fidelity.

### Variant A_noGAN

| Epoch | PSNR | LPIPS | Discriminator AUC |
|---|---:|---:|---:|
| 1 | 38.18 dB | 0.1561 | N/A |
| 15 | 38.18 dB | 0.1520 | N/A |
| 30 | 38.17 dB | 0.1491 | N/A |

Observed behavior:

- Very stable PSNR throughout training.
- Lower perceptual distance than A0.
- LPIPS remains higher than the adversarial variants.

### Variant B — Attention

| Epoch | PSNR | LPIPS | Discriminator AUC |
|---|---:|---:|---:|
| 1 | 38.16 dB | 0.1464 | 0.892 |
| 15 | 37.39 dB | 0.0636 | 0.934 |
| 30 | 37.38 dB | 0.0609 | 0.945 |

The best reported LPIPS values were approximately 0.0581 at epochs 26 and 28.

### Variant C — Structural Variant

| Epoch | PSNR | LPIPS | Discriminator AUC |
|---|---:|---:|---:|
| 1 | 38.28 dB | 0.1650 | 0.902 |
| 15 | 37.88 dB | 0.1052 | 0.990 |
| 30 | 37.75 dB | 0.0877 | 0.993 |

Observed behavior:

- Higher final PSNR than A and B.
- LPIPS decreases substantially during training.
- The discriminator AUC approaches 0.993.

**Important:** discriminator AUC measures discrimination between real and generated images. It is not a dermatological classification accuracy or a clinical diagnostic metric.

## 8.3 Comparative Analysis

| Variant | Final PSNR | Final LPIPS | Main Observation |
|---|---:|---:|---|
| A0 | 38.449 dB | 0.1905 | Best reported pixel-level validation reference |
| A | 37.36 dB | 0.0594 | Strong perceptual improvement |
| A_noGAN | 38.17 dB | 0.1491 | Stable reconstruction |
| B | 37.38 dB | 0.0609 | Attention-enabled perceptual improvement |
| C | 37.75 dB | 0.0877 | Stronger PSNR among GAN variants |

These results illustrate the trade-off between pixel-level reconstruction and perceptual quality.

A0 remains the strongest reported PSNR reference, while adversarial variants achieve lower LPIPS values.

No final model winner should be declared solely from these validation measurements. A complete test-set comparison is required, together with downstream utility and hallucination analysis.

---

# 9. Installation and Local Execution

## 9.1 Prerequisites

- Windows 10 or Windows 11.
- Python compatible with the installed PyTorch version.
- NVIDIA GPU with a compatible driver for CUDA acceleration (optional but recommended).
- Git.
- Access to the internet for initial dataset and pretrained-weight downloads.
- Sufficient disk space for datasets, checkpoints, and experiment outputs.

The reported local execution used:

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
Device: CUDA
```

## 9.2 Clone the Repository

Replace the URL with the URL of your own GitHub repository.

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

## 9.3 Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows CMD:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

## 9.4 Install PyTorch with CUDA Support

Install a PyTorch and TorchVision combination compatible with your NVIDIA driver and Python version.

Use the official installation selector:

https://pytorch.org/get-started/locally/

After installation, verify CUDA:

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
```

Expected hardware identification:

```text
CUDA available: True
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
```

If CUDA is not available, the notebook can use CPU mode, although complete training will be significantly slower.

## 9.5 Install Remaining Dependencies

```bash
pip install medmnist==3.0.2
pip install lpips scikit-learn numpy pandas matplotlib pillow tqdm jupyterlab
```

TorchVision must be installed in a version compatible with the installed PyTorch package.

## 9.6 Prepare Project Files

Ensure the following files are available:

```text
medsr_models.py
notebooks/
```

The `medsr_models.py` module must be accessible from the notebook's Python import path.

Dataset metadata and required shared files should be available in the directory configured by the notebook.

## 9.7 Launch Jupyter

```bash
jupyter lab
```

Alternatively:

```bash
jupyter notebook
```

Open the MedSuperRes Gen V3 notebook and execute its cells in the intended order.

## 9.8 Main Configuration

The key experiment settings are:

```python
QUICK = False
SEED = 42
SPLIT = "corrected"
AUGMENT = True

CPU_MODE = not torch.cuda.is_available()

REQUIRE_A0_BEATS_BICUBIC = not CPU_MODE
```

Parameter descriptions:

| Parameter | Meaning |
|---|---|
| `QUICK` | Quick execution or complete experiment |
| `SEED` | Random seed |
| `SPLIT` | Corrected or original data split |
| `AUGMENT` | Enables paired geometric augmentation |
| `CPU_MODE` | Automatic CPU/GPU selection |
| `REQUIRE_A0_BEATS_BICUBIC` | Enforces baseline comparison in GPU mode |

For complete experiments, use `QUICK = False`.

## 9.9 Checkpoint Recovery

The training workflow includes automatic recovery through saved `*_last.pth` files.

The checkpoint mechanism stores training state and supports resuming interrupted experiments.

Typical artifacts include:

```text
srresnet_A0_best.pth
A0_last.pth
*_best.pth
*_last.pth
```

Do not delete the last checkpoints before confirming that the corresponding experiment has completed successfully.

## 9.10 Optional HAM10000 Segmentation

To enable optional segmentation evaluation, provide the archive:

```text
HAM10000_segmentations_lesion_tschandl.zip
```

The archive is available through Harvard Dataverse:

https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T

Place it in the directory expected by the notebook.

Without the segmentation archive, the other super-resolution experiments can still run, but the corresponding Dice evaluation is omitted.

---

# 10. Repository Structure and Artifacts

The recommended GitHub organization is:

```text
MedSuperRes-Gen/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── medsr_models.py
│
├── notebooks/
│   └── MedSuperRes-v3.ipynb
│
├── configs/
│   └── experiment configuration files
│
├── data/
│   ├── raw/
│   └── processed/
│
├── checkpoints/
│   ├── srresnet_A0_best.pth
│   ├── A0_last.pth
│   └── variants/
│
├── outputs/
│   ├── class_distribution.csv
│   ├── a0_history.csv
│   └── gan_lambdas.json
│
├── figures/
│   └── a0_vs_bicubic.png
│
└── docs/
    └── experimental documentation/
```

This is a recommended repository structure. Actual local paths may differ.

## 10.1 Local Experiment Artifacts

The reported local execution used an experiment directory similar to:

```text
MedSuperRes-v3/
│
├── shared_corrected/
│   ├── combined_metadata_corrected-HAM10000_corrected.csv
│   ├── dermamnist_split_info.csv
│   └── HAM10000_metadata.csv
│
└── corrected_seed42/
    │
    ├── checkpoints/
    │   ├── srresnet_A0_best.pth
    │   ├── A0_last.pth
    │   └── variant checkpoints
    │
    ├── outputs/
    │   ├── class_distribution.csv
    │   ├── a0_history.csv
    │   └── gan_lambdas.json
    │
    └── figures/
        └── a0_vs_bicubic.png
```

## 10.2 Large Files and Git

Medical datasets and trained checkpoints can occupy substantial storage space.

For repository management:

- Do not upload confidential or restricted medical data.
- Avoid committing large checkpoint files directly to Git.
- Store generated outputs separately when possible.
- Use Git LFS or an external storage solution when model weights must be distributed.
- Keep metadata and experiment configurations versioned when licensing permits.

---

# 11. Reproducibility and Limitations

## 11.1 Reproducibility

The project implements several mechanisms to support reproducible experiments.

| Aspect | Implementation |
|---|---|
| Global seed | Python, NumPy, PyTorch and CUDA |
| Experiment seed | `SEED = 42` |
| Epoch-specific randomness | `SEED * 1000 + epoch` |
| Data split | Corrected lesion-aware split |
| Configuration | Explicit notebook parameters |
| Checkpoint selection | Validation-based |
| Checkpoint recovery | Atomic checkpoint saving |
| Training history | CSV exports |
| GAN loss weighting | `gan_lambdas.json` |

## 11.2 Known Limitations

### Reconstruction and Perceptual Trade-off

The GAN variants reduce LPIPS considerably, but this improvement can come with a decrease in validation PSNR relative to A0.

Consequently, perceptual similarity and pixel-level fidelity must be analyzed together.

### Limited Evaluation Outputs

The supplied notebook outputs include the A0 training and the 30-epoch training of variants A, A_noGAN, B, and C.

The later test-set, ResNet-18, segmentation, bootstrap, hallucination, and multi-seed results are not included in those outputs.

### Clinical Reliability

A super-resolution model may generate plausible details that are not present in the original low-resolution image.

Such details must not be interpreted as verified clinical evidence.

### Segmentation Dependencies

Dice evaluation depends on the availability and correct alignment of lesion masks from HAM10000.

### Generalization

The results obtained with a fixed random seed and validation split do not establish robustness across different random partitions or populations.

Multi-seed and full test-set evaluation are required.

### GPU and CPU Performance

The reported local training used a CUDA-enabled NVIDIA RTX 4060 Laptop GPU.

GPU training performance should not be confused with CPU inference performance or measurements from other hardware configurations.

---

# 12. Future Work

| Priority | Action | Scientific Objective |
|---|---|---|
| P1 — Immediate | Complete test-set evaluation, ResNet-18 classification, segmentation, hallucination analysis and bootstrap | Verify generalization and diagnostic utility |
| P2 — Short term | Repeat training using multiple seeds, such as 43 and 44 | Quantify inter-seed variability |
| P3 — Medium term | Compare corrected and original dataset splits | Measure the influence of lesion-level leakage prevention |
| P4 — Medium term | Study LR bicubic versus blur-and-noise degradation | Evaluate robustness to different input conditions |
| P5 — Long term | Tune perceptual, adversarial, edge and SSIM loss weights | Improve structural fidelity without introducing hallucinations |

The ultimate objective is to develop super-resolution systems that improve image quality while maintaining a scientifically defensible level of structural and diagnostic reliability.

---

# 13. Version française

## 13.1 Présentation Scientifique

**MedSuperRes Gen V3** est un projet de deep learning consacré à la super-résolution ×4 d'images dermatologiques.

Le système transforme des images basse résolution de 32 × 32 pixels en images haute résolution de 128 × 128 pixels.

L'approche repose sur des générateurs résiduels SRNet sans BatchNorm, avec une reconstruction définie par :

\[
SR(LR)=Bicubic(LR)+Résidu_{\theta}(LR)
\]

Le projet explore différentes configurations, depuis un modèle de base optimisé avec une perte L1 jusqu'à des variantes perceptuelles, adversariales et structurelles.

## 13.2 Problématique et Contributions

L'objectif est d'améliorer la résolution des images tout en préservant les structures dermatologiques et en limitant les détails artificiellement générés.

Les principales contributions sont :

- Architecture résiduelle SRNet sans BatchNorm.
- Initialisation du résidu à zéro.
- Comparaison entre les variantes A0, A, A_noGAN, B et C.
- Perte perceptuelle VGG19.
- Discriminateur PatchGAN avec spectral normalization.
- Attention par canal.
- Perte de contours Sobel et SSIM différentiable.
- Découpage corrigé sans fuite de `lesion_id`.
- Entraînement local avec sauvegarde et reprise automatique.

## 13.3 Données et Entraînement

Le projet utilise DermaMNIST à résolution 128 × 128, avec une construction de paires LR/HR et un facteur de super-résolution ×4.

Les images LR sont générées par interpolation bicubique et peuvent également subir un flou gaussien et un bruit contrôlé.

Le découpage corrigé comporte une vérification explicite de l'absence de lésions communes entre train, validation et test.

Le modèle A0 a été entraîné pendant 100 époques, puis les variantes A, A_noGAN, B et C pendant 30 époques sur l'environnement local.

## 13.4 Environnement Local

L'exécution rapportée a été effectuée sur :

```text
Device: CUDA
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
CPU_MODE: False
```

Les expériences utilisent PyTorch, TorchVision, MedMNIST, LPIPS, NumPy, Pandas, Matplotlib et Scikit-learn.

## 13.5 Résultats Principaux

| Variante | PSNR validation final | LPIPS validation final |
|---|---:|---:|
| A0 | 38.449 dB | 0.1905 |
| A | 37.36 dB | 0.0594 |
| A_noGAN | 38.17 dB | 0.1491 |
| B | 37.38 dB | 0.0609 |
| C | 37.75 dB | 0.0877 |

A0 obtient le meilleur PSNR parmi les valeurs rapportées. Les variantes adversariales améliorent la similarité perceptuelle mesurée par LPIPS, avec un compromis sur la fidélité pixel par pixel.

Ces valeurs sont des résultats de validation issus de l'exécution locale et non des performances définitives sur le jeu de test indépendant.

## 13.6 Installation Rapide

Créer un environnement virtuel :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Installer PyTorch avec CUDA compatible avec le GPU :

https://pytorch.org/get-started/locally/

Installer les dépendances complémentaires :

```bash
pip install medmnist==3.0.2 lpips scikit-learn numpy pandas matplotlib pillow tqdm jupyterlab
```

Vérifier le GPU :

```python
import torch

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

Lancer le notebook :

```bash
jupyter lab
```

Ouvrir ensuite le notebook MedSuperRes Gen V3 et exécuter les cellules dans l'ordre.

## 13.7 Limites et Perspectives

Les sorties disponibles documentent l'entraînement du modèle A0 et des variantes A, A_noGAN, B et C.

Les résultats des évaluations avancées sur le test indépendant, la classification ResNet-18, la segmentation HAM10000, le bootstrap et les hallucinations restent à compléter.

La prochaine étape consiste à établir une comparaison statistique robuste sur plusieurs graines, puis à vérifier que l'amélioration visuelle ne dégrade pas l'utilité diagnostique.

---

# 14. License and Medical Disclaimer

## License

A license must be added to the repository root according to the authors' distribution intentions.

Dataset licenses, pretrained-model terms, and third-party library licenses remain applicable.

## Medical Disclaimer

MedSuperRes Gen is an educational and research project.

The reconstructed images are algorithmic estimates and may contain generated details, artifacts, or distortions.

They are not a substitute for original clinical images, professional medical interpretation, or validated diagnostic systems.

**Super-resolution must not be used as independent evidence for medical diagnosis.**

---

**MedSuperRes Gen V3 — Medical Image Super-Resolution, Structural Fidelity and Reproducible Deep Learning Research.**
