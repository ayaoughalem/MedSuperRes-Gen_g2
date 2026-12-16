# 🔬 MedSuperRes Gen — Version 3 (Complète)

Super-résolution $\times 4$ d'images dermatologiques ($32 \times 32 \rightarrow 128 \times 128$) basée sur des réseaux résiduels (`SRNet`) sans `BatchNorm`, entraînés en local sur GPU avec une sortie résiduelle (`bicubique(LR) + résidu`), un découpage sans fuite de lésion (`DermaMNIST-C` / `HAM10000`) et une évaluation multi-graines incluant classification (`ResNet-18`), segmentation (`HAM10000`) et analyse des hallucinations.

`PyTorch` `Python` `MedMNIST` `LPIPS` `TorchVision` `Code style: black`

---

## 📋 Table des Matières

1. [Présentation Scientifique](#1-présentation-scientifique)
2. [Problématique et Questions de Recherche](#2-problématique-et-questions-de-recherche)
3. [Architecture Globale et Variantes](#3-architecture-globale-et-variantes)
4. [Modèles et Pertes (`medsr_models.py` & Notebook)](#4-modèles-et-pertes)
5. [Données et Découpage Sans Fuite](#5-données-et-découpage-sans-fuite)
6. [Méthodologie d'Entraînement et d'Évaluation](#6-méthodologie-dentraînement-et-dévaluation)
7. [Technologies et Bibliothèques Utilisées](#7-technologies-et-bibliothèques-utilisées)
8. [Résultats Observés dans l'Exécution Locale](#8-résultats-observés-dans-lexécution-locale)
9. [Installation et Exécution Locale](#9-installation-et-exécution-locale)
10. [Structure des Fichiers et Artefacts](#10-structure-des-fichiers-et-artefacts)
11. [Reproductibilité et Limitations](#11-reproductibilité-et-limitations)
12. [Perspectives Futures](#12-perspectives-futures)

---

## 1. Présentation Scientifique

**MedSuperRes Gen — Version 3** est un pipeline complet de super-résolution d'images dermatologiques ($\times 4$, de $32 \times 32$ vers $128 \times 128$) conçu pour préserver la fidélité structurelle, la texture perceptuelle et l'utilité clinique/diagnostique (classification et segmentation de lésions cutanées).

Contrairement à une approche purement pixel-wise ou à un découpage naïf exposant à la fuite de données entre ensembles, le notebook intègre :
* Une formulation résiduelle explicite : $\text{Sortie} = \text{bicubique}(\text{LR}) + \text{résidu}$.
* L'absence totale de `BatchNorm` dans les générateurs et le discriminateur `PatchGAN` à normalisation spectrale (`spectral_norm`).
* Une vérification stricte de l'absence de `lesion_id` commun entre `train`, `val` et `test` sur le découpage `corrected` (`DermaMNIST-C`).
* Un protocole d'exécution locale sur **NVIDIA GeForce RTX 4060 Laptop GPU** (`cuda`) avec reprise automatique après coupure (`*_last.pth`) et bascule automatique en `CPU_MODE` sans GPU.

### Objectifs d'Évaluation

| Axe d'Évaluation | Métriques / Analyses | Jeu de Données / Modèle |
| :--- | :--- | :--- |
| Fidélité & Qualité Perceptuelle | L1, PSNR, SSIM différentiable, LPIPS (`alex`), intervalles de confiance par bootstrap | `DermaMNIST` ($128 \times 128$ HR / $32 \times 32$ LR) |
| Utilité Diagnostique | Classification multi-classes (`ResNet-18` ImageNet affiné sur HR) | 7 classes dermatologiques (`HAM10000` / `DermaMNIST`) |
| Précision Anatomique | Segmentation de lésion (score Dice si masques présents) | Masques `HAM10000_segmentations_lesion_tschandl.zip` |
| Fiabilité & Risque Clinique | Diagnostic des hallucinations et analyse par lésion / graine (`SEED`) | Section 8 & agrégation multi-graines (Section 9) |

---

## 2. Problématique et Questions de Recherche

### Problématique Principale
Comment reconstruire des images dermatologiques $128 \times 128$ à partir d'entrées basse résolution $32 \times 32$ en évitant le lissage excessif de la perte L1 pure et les artefacts/hallucinations des approches génératives adverses, tout en garantissant l'étanchéité par lésion entre `train`, `val` et `test` et la stabilité sur plusieurs graines aléatoires ?

### Questions de Recherche (RQ)

| RQ | Description |
| :--- | :--- |
| **RQ1** | L'entraînement préalable d'un générateur résiduel de base **A0** (perte L1 seule, 100 époques, scheduler cosinus, sans `BatchNorm`) surpasse-t-il systématiquement l'interpolation bicubique en validation (`REQUIRE_A0_BEATS_BICUBIC`) ? |
| **RQ2** | Comment l'ajout d'une perte perceptuelle `VGG19` (`conv4_4`), d'une perte d'entraînement adversarial (`SNPatchDiscriminator`) avec pondération automatique (`gan_lambdas.json`), d'une attention par canal (`ResBlock` variante B) et d'une perte de contours Sobel / SSIM influence-t-il le compromis PSNR / LPIPS par rapport à `A0` ? |
| **RQ3** | Dans quelle mesure les modèles restaurés préservent-ils la séparabilité diagnostique (`ResNet-18`), la délimitation des lésions (Dice) et la stabilité statistique selon la graine (`SEED`) et l'absence d'hallucinations ? |

### Contributions du Notebook
* **Étanchéité des données vérifiée par lésion** : contrôle explicite de l'intersection des `lesion_id` (`0` lésion commune entre `train/val`, `train/test` et `val/test` en mode `corrected`) et cohérence des étiquettes (`DX` vs `label`).
* **Générateur résiduel `SRNet` initialisé à l'identité résiduelle** : tête/queue d'extraction/reconstruction et queue initialisée à zéro (`nn.init.zeros_`) afin que la sortie initiale corresponde exactement à `bicubic_up(lr)`.
* **Équilibrage automatique des pertes perceptuelle et adversariale** : calcul de `lam_perc` (`PERC_SHARE = 0.5`) et `lam_adv` (`ADV_SHARE = 0.1`) à partir des moyennes mesurées sur `A0` (`gan_lambdas.json`), combiné à un pré-échauffement du discriminateur (`WARMUP_D_ITERS = 300` en mode complet) et à une garde `MAX_PSNR_DROP = 1.5` dB dans `is_better`.

---

## 3. Architecture Globale et Variantes

Le notebook organise l'expérimentation autour d'un socle `A0` suivi de variantes d'entraînement (`A`, `A_noGAN`, `B`, `C`, etc.), avec séparation des artefacts partagés (`shared_{SPLIT}{suffix}`) et des dossiers par graine (`{SPLIT}_seed{SEED}{suffix}`).

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                   MEDSUPERRES GEN V3 — ARCHITECTURE LOCALE                  │
├────────────────────┬─────────────────────────┬──────────────────────────────┤
│ ÉTAPE / COMPOSANT  │ MÉCANISME CLÉ           │ ÉTAT DANS LE NOTEBOOK FOURNI │
├────────────────────┼─────────────────────────┼──────────────────────────────┤
│ Découpage Données  │ DermaMNIST-C corrigé    │ Exécuté : 0 fuite de lésion  │
│                    │ Vérification lesion_id  │ (train/val/test)             │
├────────────────────┼─────────────────────────┼──────────────────────────────┤
│ Modèle de Base A0  │ SRNet + L1 seule        │ Exécuté : 100 époques       │
│                    │ 100 ép., LR cosinus     │ Val PSNR 38.449 dB           │
│                    │                         │ (vs Bicubique 37.239 dB)     │
├────────────────────┼─────────────────────────┼──────────────────────────────┤
│ Variantes GAN      │ A, A_noGAN, B, C        │ Exécuté : 30 époques         │
│                    │ VGG19 + SN-PatchGAN     │ sur corrected_seed42         │
│                    │ (depuis A0)             │ (RTX 4060 Laptop GPU)        │
├────────────────────┼─────────────────────────┼──────────────────────────────┤
│ Évaluation & Diag. │ ResNet-18, Dice,        │ Cellules définies ; sorties  │
│                    │ Hallucinations, Seeds   │ non affichées après cellule 9 │
└────────────────────┴─────────────────────────┴──────────────────────────────┘
## 4. Modèles et Pertes

### 4.1 Architecture du Générateur (`SRNet` dans `medsr_models.py`)

| Composant | Spécification |
| :--- | :--- |
| Classe | `SRNet` (`medsr_models.py`) |
| Entrée | Tenseur LR `(B, 3, 32, 32)` normalisé dans `[0, 1]` |
| Sortie | `bicubic_up(lr) + tail(up(h + body(h)))` (super-résolution $\times 4 \rightarrow 128 \times 128$, bornée avec `.clamp(0, 1)` à l'évaluation) |
| Tête (`head`) | `Conv2d(3, c, kernel_size=9, padding=4)` + `PReLU()` (`c=64` par défaut) |
| Corps (`body`) | `blocks=8` blocs `ResBlock(c, attention)` + `Conv2d(c, c, kernel_size=3, padding=1)` |
| Bloc résiduel (`ResBlock`) | `Conv2d(c, c, 3, padding=1)` $\rightarrow$ `PReLU()` $\rightarrow$ `Conv2d(c, c, 3, padding=1)` ; **sans BatchNorm** |
| Attention optionnelle (`attention=True`) | `AdaptiveAvgPool2d(1)` $\rightarrow$ `Conv2d(c, c//8, 1)` $\rightarrow$ `ReLU` $\rightarrow$ `Conv2d(c//8, c, 1)` $\rightarrow$ `Sigmoid` (biais initialisé à `4.0`, poids final initialisé à zéro) |
| Sur-échantillonnage (`up`) | Deux étages `Conv2d(c, c*4, 3, padding=1)` + `PixelShuffle(2)` + `PReLU()` ($\times 2 \times 2 = \times 4$) |
| Queue (`tail`) | `Conv2d(c, 3, kernel_size=9, padding=4)`, poids et biais initialisés à zéro |

### 4.2 Nombre de Paramètres (`SRNet` & `SNPatchDiscriminator`)

| Module | Paramètres |
| :--- | :--- |
| Générateur `SRNet()` (sans attention) | `954,382` |
| Générateur `SRNet(attention=True)` | `963,150` |
| Discriminateur `SNPatchDiscriminator()` | `2,764,737` |

### 4.3 Discriminateur et Fonctions de Perte
* **Discriminateur (`SNPatchDiscriminator`)** : `PatchGAN` sans `BatchNorm` utilisant `spectral_norm` sur des convolutions `4×4` (`base=64`, strides `2, 2, 2, 1, 1`), `LeakyReLU(0.2)`, opérant sur l'entrée mise à l'échelle `x * 2.0 - 1.0` (`[0, 1] → [-1, 1]`).
* **Perte Perceptuelle (`VGGPerceptual`)** : distance `L1` entre les cartes de caractéristiques issues des 26 premières couches de `VGG19` (`VGG19_Weights.IMAGENET1K_V1`, `conv4_4` avant activation), normalisées avec moyenne `[0.485, 0.456, 0.406]` et écart-type `[0.229, 0.224, 0.225]`, poids `VGG` figés.
* **Perte de Contours (`edge_loss`)** : différence `L1` entre les amplitudes de gradient Sobel `3×3` (normalisées par `8.0`) calculées canal par canal (`groups=c`) entre prédiction et cible.
* **SSIM Différentiable (`differentiable_ssim`)** : SSIM local par fenêtres `11×11` (`avg_pool2d`, $C_1 = 0.01^2$, $C_2 = 0.03^2$).
* **Sélection du Meilleur Checkpoint (`is_better`)** : privilégie le plus faible `LPIPS` parmi les époques conservant `val["psnr"] >= ref["psnr"] - MAX_PSNR_DROP` (`MAX_PSNR_DROP = 1.5` dB).

---

## 5. Données et Découpage Sans Fuite

Le notebook utilise `DermaMNIST` (`size=128`) associé aux métadonnées et au découpage corrigé `DermaMNIST-C` (`combined_metadata_corrected-HAM10000_corrected.csv`, `dermamnist_split_info.csv`, `HAM10000_metadata.csv`) téléchargés et mis en cache dans `SHARED`.

### Répartition par Classe (`SPLIT = "corrected"`, `SEED = 42`)

| Classe | Train | Val | Test |
| :--- | :---: | :---: | :---: |
| Actinic keratoses | 273 | 19 | 35 |
| Basal cell carcinoma | 448 | 22 | 44 |
| Benign keratosis | 944 | 50 | 105 |
| Dermatofibroma | 102 | 5 | 8 |
| Melanoma | 1021 | 22 | 70 |
| Melanocytic nevi | 5309 | 448 | 948 |
| Vascular lesions | 118 | 7 | 17 |

* **Vérification d'absence de fuite** : `0` lésion (`lesion_id`) commune entre `train / val`, `train / test` et `val / test`.
* **Construction des paires LR / HR (`build`)** : à partir des images HR `128×128`, redimensionnement `BICUBIC` vers `32×32` (`lr_bicubic`), ainsi qu'une version floutée/bruitée (`GaussianBlur(0.6)` + bruit gaussien $\sigma = 0.02$ avec graine `seed + k`, `lr_blur_noise`).
* **Augmentation géométrique synchrone (`augment`)** : retournement horizontal aléatoire (`p = 0.5`) et rotation multiple de $90^\circ$ (`k in {0, 1, 2, 3}`) appliqués conjointement aux tenseurs `lr` et `hr` lorsque `AUGMENT = True`.

---

## 6. Méthodologie d'Entraînement et d'Évaluation

### Chaîne d'Exécution
1. **Configuration & Graine** : `QUICK = False`, `SEED = 42`, `SPLIT = "corrected"`, `AUGMENT = True`, `BATCH_SIZE = 16`, `set_seed(SEED)` et `set_seed(SEED * 1000 + epoch)` par époque d'entraînement.
2. **Entraînement `A0` (`train_a0`)** : `SRNet` entraîné pendant `A0_EPOCHS = 100` époques (`Adam`, `lr = 2e-4`, `CosineAnnealingLR` jusqu'à `eta_min = 1e-6`, perte `L1`) avec sauvegarde atomique (`save_atomic`) de `srresnet_A0_best.pth` et `A0_last.pth`.
3. **Calcul des Pondérations (`get_shared_lambdas`)** : estimation sur `A0` des facteurs `lam_perc` (`PERC_SHARE = 0.5`) et `lam_adv` (`ADV_SHARE = 0.1`) enregistrés dans `gan_lambdas.json`.
4. **Entraînement des Variantes (`train_srgan`)** : `GAN_EPOCHS = 30` époques, `LR_G = 5e-5`, `LR_D = 1e-4` (`Adam`, `betas=(0.5, 0.999)`), `LABEL_REAL = 0.9`, pré-échauffement du discriminateur `WARMUP_D_ITERS = 300`, suivi de `val PSNR`, `val LPIPS` et `AUC(D)` (`roc_auc_score`).
5. **Évaluation Avancée, Classification, Segmentation & Diagnostic** : cellules suivantes du notebook prévues pour l'évaluation sur le jeu de test (`EVAL_LIMIT`), l'entraînement/évaluation du classifieur (`CLS_EPOCHS = 15`), la segmentation (`SEG_EPOCHS = 20`, optionnelle selon la présence des masques `HAM10000`), le bootstrap (`N_BOOT = 1000`) et l'analyse des hallucinations.

### Environnement Matériel et Logiciel Constaté
* **Dossier de travail** : `C:\Users\elkar\Documents\Houda` (`RUN_DIR` : `C:\Users\elkar\Documents\Houda\MedSuperRes-v3\corrected_seed42`)
* **Matériel** : `Device : cuda | NVIDIA GeForce RTX 4060 Laptop GPU` (`CPU_MODE = False`)
* **Paquets importés / vérifiés** : `torch` (`cuda`), `torchvision`, `medmnist` (`3.0.2`), `lpips` (`net="alex"`), `scikit-learn` (`roc_auc_score`), `numpy`, `pandas`, `matplotlib`, `Pillow`, `tqdm`

---

## 7. Technologies et Bibliothèques Utilisées

| Catégorie | Bibliothèque / Outil | Rôle dans le Notebook |
| :--- | :--- | :--- |
| Deep Learning | PyTorch (`torch`, `torch.nn`, `F`, `optim`, `spectral_norm`) | Modèles `SRNet`, `SNPatchDiscriminator`, pertes et boucles d'entraînement sur `cuda` |
| Vision & Pré-entraînés | `torchvision.models` (`vgg19`), `Pillow` (`Image`, `ImageFilter`) | Extraction perceptuelle `VGG19` (`conv4_4`), redimensionnement bicubique et flou gaussien |
| Données Médicales | `medmnist` (`3.0.2`, `DermaMNIST`) | Chargement des images dermatologiques `128×128` et étiquettes |
| Métriques Perceptuelles & ROC | `lpips` (`net="alex"`), `scikit-learn` (`roc_auc_score`) | Calcul de `LPIPS` en validation et de l'`AUC` du discriminateur |
| Données & Visualisation | `pandas`, `numpy`, `matplotlib`, `tqdm.auto` | Tableaux de distribution par classe, export CSV, courbes d'entraînement et barres de progression |

---

## 8. Résultats Observés dans l'Exécution Locale

Les sorties suivantes proviennent directement des cellules exécutées dans le notebook (`corrected_seed42`, `NVIDIA GeForce RTX 4060 Laptop GPU`) :

### 8.1 Modèle de Base `A0` (100 Époques)

| Modèle / Baseline | Val PSNR | Écart vs Bicubique | Note |
| :--- | :---: | :---: | :--- |
| Bicubique (`bicubic_up`) | `37.239 dB` | — | Référence validation |
| **A0** (meilleur / fin d'entraînement) | **`38.449 dB`** | **`+1.210 dB`** | Train L1 passé de `0.01077` (ép. 01) à `0.00947` (ép. 100) |

### 8.2 Variantes Entraînées sur 30 Époques (Référence Validation `A0` : PSNR `38.45 dB`, LPIPS `0.1905`)

| Variante | Ép. 01 (PSNR / LPIPS / AUC(D)) | Ép. 15 (PSNR / LPIPS / AUC(D)) | Ép. 30 (PSNR / LPIPS / AUC(D)) | Comportement Observé |
| :--- | :---: | :---: | :---: | :--- |
| **A** | `38.13 dB` / `0.1419` / `0.884` | `37.47 dB` / `0.0695` / `0.947` | `37.36 dB` / `0.0594` / `0.941` | Forte baisse de LPIPS (`0.1419 → 0.0594`) avec léger recul du PSNR (`-1.09 dB` vs A0) |
| **A_noGAN** | `38.18 dB` / `0.1561` / `nan` | `38.18 dB` / `0.1520` / `nan` | `38.17 dB` / `0.1491` / `nan` | PSNR très stable (`~38.17–38.20 dB`), LPIPS plus élevé (`0.1491`) qu'avec GAN |
| **B** | `38.16 dB` / `0.1464` / `0.892` | `37.39 dB` / `0.0636` / `0.934` | `37.38 dB` / `0.0609` / `0.945` | LPIPS abaissé jusqu'à `0.0581` (ép. 26 et 28), `0.0609` à l'ép. 30 |
| **C** | `38.28 dB` / `0.1650` / `0.902` | `37.88 dB` / `0.1052` / `0.990` | `37.75 dB` / `0.0877` / `0.993` | PSNR plus élevé en fin de parcours (`37.75 dB`) avec LPIPS à `0.0877` et `AUC(D)` proche de `0.993` |

> **Note d'exécution** : dans le document fourni, les sorties s'arrêtent à la fin de la cellule 9 (fin des 30 époques de la variante `C` et affichage de la figure associée). Les résultats des cellules situées après la cellule 9 (évaluation test, classifieur `ResNet-18`, segmentation/Dice, diagnostic d'hallucinations et agrégation multi-graines) n'apparaissent pas dans les sorties enregistrées du notebook.

---

## 9. Installation et Exécution Locale

### 9.1 Prérequis et Environnement Local
* Environnement local avec GPU NVIDIA compatible CUDA (`NVIDIA GeForce RTX 4060 Laptop GPU` constaté lors de l'exécution) ou CPU (bascule automatique via `CPU_MODE = not torch.cuda.is_available()`).
* Accès réseau au premier lancement pour télécharger `DermaMNIST` (`size=128`), les poids `VGG19` / `LPIPS` et les fichiers CSV de `DermaMNIST-C` mis en cache dans `SHARED`.

### 9.2 Activation de l'Environnement et Lancement
```powershell
# Depuis le répertoire de travail local (ex. C:\Users\elkar\Documents\Houda)
.\.venv\Scripts\activate
jupyter lab
