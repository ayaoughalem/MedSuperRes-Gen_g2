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
