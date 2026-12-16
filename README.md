# MedSuperRes-Gen
### AI-Based Medical Image Super-Resolution for Dermatological Images

**MedSuperRes-Gen** is a deep learning project focused on enhancing the spatial resolution of dermatological images using Super-Resolution (SR) techniques. The project investigates neural network architectures designed to reconstruct high-resolution images from low-resolution inputs.

## Project Overview

The project uses the DermaMNIST dataset to study ×4 image super-resolution, transforming images from 32 × 32 pixels to 128 × 128 pixels.

The experimental workflow includes:
- Low-resolution image generation using bicubic downsampling, blur, and noise.
- Training and evaluation of multiple super-resolution architectures.
- Comparison using image quality metrics.
- Investigation of attention mechanisms and structural similarity objectives.
- Evaluation of the impact of super-resolution on downstream skin-image classification.

## Models

The experimental models include:

- **A0 — SRResNet baseline**
- **A — SRGAN**
- **B — SRGAN with Attention**
- **C — SRGAN with Structural and SSIM-based objectives**

## Repository Structure

```text
MedSuperRes-Gen/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── MedSuperRes-Gen.ipynb
├── src/
├── checkpoints/
└── results/
```

The actual repository structure may differ depending on which files are included in the final release.

## Installation

Python 3.10 or a compatible version is recommended, subject to the dependencies used by the notebook.

Clone the repository:

```bash
git clone <https://github.com/ayaoughalem/MedSuperRes-Gen_g2>
cd MedSuperRes-Gen
```

Create and activate a virtual environment on Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install the dependencies listed in `requirements.txt`:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Notebook

Launch Jupyter:

```bash
jupyter notebook
```

Open the notebook under `notebooks/` and execute the cells in order.

Alternatively, open the repository in Visual Studio Code and run the notebook using a Python kernel with the required dependencies installed.

## Evaluation

The experiments investigate image reconstruction quality using metrics such as:

- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index (SSIM)
- L1 reconstruction error
- Learned Perceptual Image Patch Similarity (LPIPS)
- Downstream classification performance

Actual quantitative results should be reported in the results section once the final experimental outputs have been verified.

## Reproducibility

Dataset paths, dependency versions, random seeds, model checkpoints, and experiment configurations should be documented to facilitate reproducibility.

Large datasets and trained model weights should not be committed to Git unless their size, licensing, and distribution requirements have been checked.

## Important Notice

This project is intended for research and educational purposes. Super-resolved images are generated reconstructions and must not be interpreted as additional verified clinical evidence or used independently for medical diagnosis.

---

# Version française

## Présentation

**MedSuperRes-Gen** est un projet de deep learning consacré à l'amélioration de la résolution spatiale des images dermatologiques. Il étudie différentes architectures de super-résolution capables de reconstruire des images haute résolution à partir d'images basse résolution.

Le projet utilise le jeu de données DermaMNIST et explore une reconstruction ×4, de 32 × 32 pixels à 128 × 128 pixels.

## Objectifs

- Générer des images basse résolution à partir d'images de référence.
- Comparer plusieurs architectures de super-résolution.
- Étudier l'apport des mécanismes d'attention.
- Évaluer la qualité de reconstruction avec des métriques quantitatives.
- Analyser l'impact de la super-résolution sur une tâche de classification en aval.

## Exécution

Après l'installation des dépendances, lancer Jupyter Notebook :

```bash
jupyter notebook
```

Ouvrir ensuite le notebook dans le dossier `notebooks/` et exécuter les cellules dans l'ordre prévu.

## Limites

La super-résolution produit une reconstruction estimée des détails. Les images générées sont destinées à la recherche et à l'expérimentation ; elles ne constituent pas une preuve clinique supplémentaire.

## Licence

À définir selon les droits du projet, du code et du jeu de données utilisés.
