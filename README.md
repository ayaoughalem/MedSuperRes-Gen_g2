<h1 align="center">🔬 MedSuperRes Gen — v3</h1>

<p align="center">
  <b>×4 super-resolution of dermoscopic images: is a sharper image a more faithful one?</b><br/>
  Residual SRNet · SRGAN · Clinical-utility evaluation · DermaMNIST-C (HAM10000)
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CUDA-ee4c2c">
  <img alt="MedMNIST" src="https://img.shields.io/badge/MedMNIST-3.0.2-green">
  <img alt="Status" src="https://img.shields.io/badge/status-research%20%2F%20educational-orange">
</p>

<p align="center">
  🇬🇧 English · <a href="#-version-française">🇫🇷 Version française</a>
</p>

> **Authors:** Aya Boughalem · Houda Moustaine · Zakaria Achmaoui · Badr Ait Lhaj Lahcen
> **Supervisor:** Oumayma Ouedhiri — EMSI Marrakech

---

## 📌 TL;DR

We upscale **32×32 → 128×128** dermoscopic images with a residual generator and compare five variants (L1 baseline, SRGAN, a no-GAN control, channel attention, structural losses). We evaluate them not only with PSNR/SSIM/LPIPS, but also on **what a downstream classifier decides** on the reconstructed images.

| Key finding | Evidence (test set, N = 1,227) |
|---|---|
| The GAN gives a much more realistic image | LPIPS **0.267 → 0.059** (bicubic → A), at the cost of **−1.1 dB** PSNR vs. A0 |
| The no-GAN control shows where the gain comes from | A_noGAN: LPIPS 0.150, PSNR 38.00 dB: the discriminator drives the perceptual gain |
| Classification improves on sharper images | accuracy 74.7 % (bicubic) → **88.0 %** (A); HR upper bound 93.0 % |
| **But** 7.2 % of correct HR decisions still change | **9 / 49 melanomas lost**, 22 false melanomas created with A |
| Attention (B) brings nothing significant | ΔPSNR(B−A) = −0.004 dB, CI [−0.009, 0.000] |
| Robustness is limited | under unseen blur + noise, every learned model falls **below bicubic** in PSNR |

> ⚠️ **Sharper ≠ more faithful.** Part of the classifier gain is a sharpness / domain-shift effect (the classifier was trained on sharp HR images only). It is not proof of diagnostic fidelity. See [Limitations](#-limitations).

---

## 📋 Table of contents

1. [Project overview](#-project-overview)
2. [Method](#-method)
3. [Dataset and leakage-free split](#-dataset-and-leakage-free-split)
4. [Training protocol](#-training-protocol)
5. [Results](#-results)
6. [Limitations](#-limitations)
7. [Installation and usage](#-installation-and-usage)
8. [Repository structure](#-repository-structure)
9. [Reproducibility](#-reproducibility)
10. [Future work](#-future-work)
11. [Version française](#-version-française)
12. [Citation, license and disclaimer](#-citation-license-and-medical-disclaimer)

---

## 🎯 Project overview

Medical images are often stored or transmitted at reduced resolution. Super-resolution can recover a more detailed view, but adversarial models can also **invent plausible yet false details**, which is dangerous in diagnosis.

This project asks three questions:

| | Research question |
|---|---|
| **RQ1** | Does a residual L1 baseline (A0) beat bicubic interpolation? |
| **RQ2** | How do perceptual, adversarial, attention and structural losses move the PSNR–LPIPS trade-off? |
| **RQ3** | Do reconstructed images preserve diagnostic information (classification, lesion segmentation, decision changes)? |

---

## 🧠 Method

### Generator — `SRNet`

```
SR(x) = Bicubic(x) + Rθ(x)
```

- Output = **bicubic upscaling + learned residual**.
- 9×9 head conv + PReLU → **8 residual blocks** (Conv–PReLU–Conv, **no BatchNorm**) → 3×3 conv with long skip → 2 × (Conv + PixelShuffle ×2 + PReLU) → 9×9 tail conv.
- The tail is **zero-initialised**: at step 0 the generator *is* bicubic, so it only learns the missing detail.
- Optional channel attention (squeeze-and-excitation style, variant B).

| Model | Parameters |
|---|---:|
| SRNet | 954,382 |
| SRNet + attention | 963,150 |
| SN-PatchGAN discriminator | 2,764,737 |

### Discriminator
PatchGAN with **spectral normalisation**, LeakyReLU(0.2), no BatchNorm, inputs scaled to [−1, 1].

### Losses

| Loss | Definition |
|---|---|
| L1 | pixel-wise reconstruction |
| Perceptual | L1 between frozen **VGG19 `conv4_4`** features (SR vs. HR) |
| Adversarial | BCE with the SN-PatchGAN, real-label smoothing 0.9 |
| Edge (C) | Sobel gradient-magnitude L1, weight 0.05 |
| SSIM (C) | `1 − SSIM` (11×11 window), weight 0.1 |

Perceptual and adversarial weights are **estimated automatically from A0** (`PERC_SHARE = 0.5`, `ADV_SHARE = 0.1`) and saved in `gan_lambdas.json`.

### Variants

| Variant | Description |
|---|---|
| **A0** | Residual SRNet, L1 only, 100 epochs |
| **A** | A0 + VGG19 perceptual + adversarial (SRGAN-style) |
| **A_noGAN** | Same as A **without the discriminator** (control) |
| **B** | A + channel attention |
| **C** | A + Sobel edge loss + (1 − SSIM) |

**Checkpoint rule:** among epochs whose validation PSNR is within **1.5 dB** of A0, keep the one with the lowest validation LPIPS.

### Evaluation tools
- **Image metrics:** PSNR, SSIM, LPIPS (AlexNet), Sobel edge error.
- **Classifier:** ResNet-18 (ImageNet init.) trained on **HR images only** — HR test accuracy **93.0 %** (1,141 / 1,227).
- **Segmentation:** U-Net, Dice **0.897** on HR validation.
- **Statistics:** lesion-level paired bootstrap (1,000 resamples, seed 42).

---

## 🗂️ Dataset and leakage-free split

**DermaMNIST-C** at 128×128 (HAM10000, 7 classes) with a **corrected, lesion-aware split**: the same `lesion_id` never appears in two partitions.

| Split | Images |
|---|---:|
| Train | 8,215 |
| Validation | 573 |
| Test | 1,227 |

| Comparison | Shared lesion IDs |
|---|---:|
| Train / Val | **0** |
| Train / Test | **0** |
| Val / Test | **0** |

| Class | Train | Val | Test |
|---|---:|---:|---:|
| Actinic keratoses | 273 | 19 | 35 |
| Basal cell carcinoma | 448 | 22 | 44 |
| Benign keratosis | 944 | 50 | 105 |
| Dermatofibroma | 102 | 5 | 8 |
| Melanoma | 1,021 | 22 | 70 |
| Melanocytic nevi | 5,309 | 448 | 948 |
| Vascular lesions | 118 | 7 | 17 |

> A trivial "always nevus" classifier already reaches **77.3 %** accuracy on the test set. Always read accuracy together with macro-F1.

**Degradations.** Main input: 32×32 bicubic downsampling. Robustness test (never seen in training): Gaussian blur σ = 0.6 + noise σ = 0.02.

---

## 🏋️ Training protocol

| Stage | Setting |
|---|---|
| A0 | L1, 100 epochs, batch 16, Adam 2e-4 → cosine to 1e-6 |
| A, A_noGAN, B, C | 30 epochs from A0, LR_G 5e-5, LR_D 1e-4, Adam β₁ = 0.5, D warm-up 300 iterations |
| Augmentation | paired horizontal flip + random 90° rotations (LR/HR kept aligned) |
| Seed | 42 (single seed so far) |
| Hardware | NVIDIA GeForce RTX 4060 Laptop GPU |

---

## 📊 Results

All numbers below are on the **test set (N = 1,227)**, seed 42.

### Image quality

| Model | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | Edge err. ↓ | Dice ↑ |
|---|---:|---:|---:|---:|---:|
| Bicubic | 37.03 | 0.9006 | 0.2673 | 0.0090 | 0.8911 |
| **A0** (L1) | **38.27** | **0.9249** | 0.1917 | 0.0074 | 0.8950 |
| A (SRGAN) | 37.16 | 0.9049 | **0.0585** | 0.0078 | 0.8950 |
| A_noGAN | 38.00 | 0.9205 | 0.1500 | 0.0074 | 0.8954 |
| B (attention) | 37.16 | 0.9045 | 0.0586 | 0.0078 | 0.8949 |
| C (structural) | 37.59 | 0.9147 | 0.0871 | 0.0076 | 0.8953 |

- A0 beats bicubic by **+1.251 dB** (95 % CI [1.184, 1.320]).
- A is **−1.110 dB** vs. A0 in PSNR but cuts LPIPS by about 3×; A_noGAN is −0.835 dB vs. A (control).
- B ≈ A: ΔPSNR = −0.004 dB, CI [−0.009, 0.000] → **not significant**.
- C vs. A: +0.437 dB PSNR, +0.0285 LPIPS (more faithful, less "realistic").
- Dice barely moves (0.891 → 0.895): the lesion mask is **insensitive** to these differences.

<p align="center"><img src="figures/qualitative.png" width="85%" alt="Qualitative comparison"/></p>
<p align="center"><img src="figures/error_maps.png" width="55%" alt="Error maps"/></p>

### Training dynamics and the perception–distortion plane

<p align="center"><img src="figures/dynamics.png" width="90%" alt="Validation PSNR and LPIPS per epoch"/></p>
<p align="center"><img src="figures/pd_plane.png" width="55%" alt="Perception-distortion plane"/></p>

No variant is best on every axis: A0 wins pixel fidelity, A and B win perceptual quality, C sits in between, and A_noGAN shows the L1 + VGG loss alone does not produce the GAN effect.

### Downstream classification (ResNet-18 trained on HR)

| Input | Accuracy | Macro-F1 | Agreement with HR |
|---|---:|---:|---:|
| HR (upper bound) | 0.930 | — | — |
| Bicubic | 0.7465 | 0.3538 | 0.7498 |
| A0 | 0.7914 | 0.4148 | 0.8044 |
| **A** | 0.8802 | 0.6792 | 0.9022 |
| A_noGAN | 0.8362 | 0.5167 | 0.8460 |
| **B** | **0.8826** | **0.7018** | 0.8973 |
| C | 0.8615 | 0.5689 | 0.8810 |

Bicubic is **below** the 77.3 % trivial baseline.

<p align="center"><img src="figures/confusion.png" width="85%" alt="Confusion matrices"/></p>

### Do the decisions change? (among the 1,141 HR-correct images)

| Input | Decisions changed | Melanomas lost (of 49) | False melanomas |
|---|---:|---:|---:|
| Bicubic | 22.09 % | 23 | 96 |
| A0 | 16.74 % | 26 | 36 |
| **A** | **7.19 %** | 9 | 22 |
| A_noGAN | 12.27 % | 21 | 41 |
| B | 7.45 % | 13 | 25 |
| C | 9.38 % | 19 | 21 |

<p align="center"><img src="figures/decisions.png" width="40%" alt="Examples of changed decisions"/></p>

Even the best model changes a non-negligible share of correct decisions. A changed decision is an **indicator**, not a proof of hallucination: it would need a dermatologist's review.

### Robustness to unseen degradation (blur σ = 0.6 + noise σ = 0.02)

| Model | PSNR (dB) | LPIPS |
|---|---:|---:|
| **Bicubic** | **32.13** | 0.3656 |
| A0 | 30.63 | 0.3525 |
| A | 29.92 | **0.3045** |
| A_noGAN | 30.13 | 0.3294 |
| B | 29.79 | 0.3127 |
| C | 29.71 | 0.3376 |

Models trained on a single degradation **do not generalise** to another one.

---

## ⚠️ Limitations

- **Single seed (42).** Small differences (e.g. A vs. B) cannot be interpreted; multi-seed runs are needed.
- **128×128 "HR".** These images are already reduced compared with clinical dermoscopy.
- **Synthetic degradation** (bicubic, then blur + noise) simplifies real acquisition artefacts.
- **No dermatologist review.** "Hallucination" is inferred from decision changes only.
- **Small minority classes** (e.g. dermatofibroma: 8 test images): no reliable per-class conclusion.
- **Classifier trained on HR only.** Its gain with GAN outputs is partly a sharpness effect, not proof of fidelity.
- **Dice is insensitive** to the differences between variants.
- 28 references in the paper; only DermaMNIST-C and MedMNIST+ were verified online.

---

## 🚀 Installation and usage

**Prerequisites:** Python 3.10+, Git, an NVIDIA GPU with CUDA (optional but strongly recommended; CPU fallback is supported).

```bash
git clone https://github.com/ayaoughalem/MedSuperRes-Gen_g2.git
cd MedSuperRes-Gen_g2

python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

python -m pip install --upgrade pip
# Install a PyTorch build matching your driver: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

`requirements.txt`:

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

Check the GPU:

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
```

Run the notebook:

```bash
jupyter lab notebooks/MedSuperRes_local.ipynb
```

Main settings:

```python
QUICK = False        # full experiment
SEED = 42            # random seed
SPLIT = "corrected"  # lesion-aware split
AUGMENT = True       # paired LR/HR augmentation
CPU_MODE = not torch.cuda.is_available()
```

**Optional segmentation:** put `HAM10000_segmentations_lesion_tschandl.zip` ([Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)) where the notebook expects it. Without it, the Dice evaluation is skipped.

**Checkpoint recovery:** training saves `*_last.pth` atomically and resumes automatically after an interruption. Do not delete them before an experiment has finished.

---

## 📁 Repository structure

```text
MedSuperRes-Gen_g2/
├── README.md
├── requirements.txt
├── .gitignore
├── medsr_models.py              # SRNet, SN-PatchGAN, losses
├── notebooks/
│   └── MedSuperRes_local.ipynb
├── figures/                     # figures used in this README
├── paper/                       # IEEE article (EN/FR) and LaTeX sources
├── outputs/                     # CSV histories, gan_lambdas.json (small files only)
└── checkpoints/                 # NOT committed (use Git LFS or external storage)
```

**Large files:** do not commit datasets or `.pth` checkpoints. Use Git LFS or external storage, and never upload restricted medical data.

---

## 🔁 Reproducibility

| Aspect | Implementation |
|---|---|
| Global seed | Python, NumPy, PyTorch, CUDA |
| Per-epoch randomness | `SEED * 1000 + epoch` |
| Data split | corrected, lesion-aware, verified (0 shared IDs) |
| Checkpoint selection | validation LPIPS within 1.5 dB PSNR of A0 |
| Loss weights | `gan_lambdas.json` |
| Statistics | paired lesion-level bootstrap, 1,000 resamples |
| Logs | CSV exports per variant |

---

## 🛣️ Future work

| Priority | Action | Goal |
|---|---|---|
| P1 | Re-run with seeds 43 and 44 (then 3–5 seeds) | quantify inter-seed variability |
| P2 | Train the classifier on SR outputs or mixed data | separate sharpness effect from fidelity |
| P3 | Test other degradations (JPEG, real downsampling kernels) | improve robustness |
| P4 | Dermatologist review of changed decisions | confirm or reject hallucinations |
| P5 | Tune perceptual/adversarial/edge/SSIM weights | better fidelity–realism trade-off |

---

# 🇫🇷 Version française

## Présentation

**MedSuperRes Gen v3** réalise la **super-résolution ×4** d'images dermoscopiques (32×32 → 128×128) avec un générateur **résiduel** (`SR = Bicubique + Résidu`) sans BatchNorm, et étudie si une image **plus nette** est aussi **plus fidèle** pour la décision diagnostique.

Cinq variantes sont comparées : **A0** (L1), **A** (SRGAN), **A_noGAN** (témoin sans discriminateur), **B** (attention par canal) et **C** (pertes structurelles Sobel + SSIM).

## Données

DermaMNIST-C (HAM10000), 7 classes, découpage **corrigé par lésion** : 8 215 images en entraînement, 573 en validation, 1 227 en test, avec **0 lésion commune** entre les ensembles.

## Résultats principaux (test, N = 1 227, graine 42)

| Modèle | PSNR (dB) | SSIM | LPIPS | Exactitude classif. | F1 macro |
|---|---:|---:|---:|---:|---:|
| Bicubique | 37,03 | 0,9006 | 0,2673 | 0,7465 | 0,3538 |
| A0 | 38,27 | 0,9249 | 0,1917 | 0,7914 | 0,4148 |
| A | 37,16 | 0,9049 | 0,0585 | 0,8802 | 0,6792 |
| A_noGAN | 38,00 | 0,9205 | 0,1500 | 0,8362 | 0,5167 |
| B | 37,16 | 0,9045 | 0,0586 | 0,8826 | 0,7018 |
| C | 37,59 | 0,9147 | 0,0871 | 0,8615 | 0,5689 |

- Le GAN divise le LPIPS par plus de 3 au prix d'environ 1,1 dB de PSNR.
- La classification s'améliore (74,7 % → 88,0 %), **en partie par effet de netteté** : le classifieur a été entraîné sur des images HR nettes.
- Avec A, **7,2 %** des décisions correctes en HR changent, dont **9 mélanomes sur 49** perdus et 22 faux mélanomes créés.
- L'attention (B) n'apporte pas d'amélioration significative.
- Face à un flou + bruit jamais vu, **tous les modèles appris passent sous le bicubique** en PSNR.

## Limites

Une seule graine (42), images 128×128, dégradation synthétique, pas d'avis de dermatologue, classes minoritaires très petites (dermatofibrome : 8 images de test), classifieur entraîné uniquement sur HR. Ces résultats ne constituent **pas** une preuve de fidélité diagnostique.

## Installation rapide

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt     # après avoir installé PyTorch avec CUDA
jupyter lab notebooks/MedSuperRes_local.ipynb
```

Exécutez ensuite les cellules dans l'ordre. L'entraînement reprend automatiquement à partir des fichiers `*_last.pth`.

## Perspectives

Relancer avec les graines 43 et 44, tester d'autres dégradations, entraîner le classifieur sur des sorties de super-résolution, et faire valider les décisions modifiées par un dermatologue.

---

## 📚 Citation, license and medical disclaimer

```bibtex
@misc{medsuperres2026,
  title  = {MedSuperRes Gen v3: x4 Super-Resolution of Dermoscopic Images and Clinical-Utility Evaluation},
  author = {Boughalem, Aya and Moustaine, Houda and Achmaoui, Zakaria and Ait Lhaj Lahcen, Badr},
  note   = {Supervised by Oumayma Ouedhiri, EMSI Marrakech},
  year   = {2026}
}
```

**License:** add a `LICENSE` file at the repository root according to the authors' intent. Dataset licenses, pretrained-model terms and third-party library licenses still apply.

**Medical disclaimer.** MedSuperRes Gen is an educational and research project. Reconstructed images are algorithmic estimates and may contain generated details, artefacts or distortions. They are not a substitute for original clinical images, professional medical interpretation or validated diagnostic systems. **Super-resolution must not be used as independent evidence for medical diagnosis.**
