# Loop-HSB : Auto-Amorçage Homomorphique Spatio-Temporel pour Petits Modèles Récurrents

<p align="center">
  <a href="../../README.md">English</a> |
  <a href="README_zh-Hans.md">简体中文</a> |
  <a href="README_zh-Hant.md">繁體中文</a> |
  <a href="README_ja.md">日本語</a> |
  <a href="README_ko.md">한국어</a> |
  <a href="README_es.md">Español</a> |
  <strong>Français</strong> |
  <a href="README_de.md">Deutsch</a> |
  <a href="README_pt.md">Português</a> |
  <a href="README_ru.md">Русский</a> |
  <a href="README_ar.md">العربية</a>
</p>

<p align="center">
  <a href="../../paper/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b.svg" alt="Paper PDF"></a>
  <a href="https://huggingface.co/FURUILONG/loop-hsb-m-final"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-ffd21e.svg" alt="Hugging Face Weights"></a>
  <a href="https://github.com/furuilon/loop-hsb/actions/workflows/ci.yml"><img src="https://github.com/furuilon/loop-hsb/actions/workflows/ci.yml/badge.svg" alt="CI Tests"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg" alt="PyTorch"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab.svg" alt="Python 3.11+"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</p>

Implémentation PyTorch officielle de **Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models** par **Ruilong Fu** (`furuilong2@gmail.com`).

- **Article** : [paper/main.pdf](../../paper/main.pdf) (source LaTeX dans [`paper/main.tex`](../../paper/main.tex))
- **Poids du modèle** : [`FURUILONG/loop-hsb-m-final`](https://huggingface.co/FURUILONG/loop-hsb-m-final) (`LoopTRM`, 4.09M paramètres) et [`FURUILONG/loop-hsb-m0-atomic`](https://huggingface.co/FURUILONG/loop-hsb-m0-atomic) (base atomique M<sub>0</sub>) — [Collection Hugging Face](https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d)

<p align="center">
  <img src="../../paper/figures/fig1_method_overview.png" alt="Vue d'ensemble de Loop-HSB" width="96%">
</p>

## Présentation

Un Transformer récurrent à poids partagés de 4.09M paramètres, pré-entraîné uniquement sur des instructions uniques (H ≤ 1), peut-il étendre son horizon de raisonnement algorithmique sans vérificateur externe, ni interpréteur, ni modèle enseignant ?

Les méthodes classiques d'auto-entraînement sans vérificateur (vote majoritaire, minimisation d'entropie) subissent un effondrement par erreurs corrélées hors distribution. **Loop-HSB** résout ce problème sur une machine virtuelle déterministe à 4 registres sur Z<sub>16</sub><sup>4</sup> (65 536 états) via quatre composants :

1. **Isolation Statique Oracle Air-Gap (`src/tiny_vm/airgap.py`)** : Un audit statique garantit que `vm_oracle.py` n'est jamais importé dans `hsb_views.py` ni `bootstrap_loop.py`.
2. **Vues Homomorphiques Hétérogènes 2+2 (`src/tiny_vm/hsb_views.py`)** : Évalue les programmes non étiquetés selon quatre graphes algébriquement distincts (π<sub>1</sub>, π<sub>2</sub> découpages décalés et déroulage `IFNZ` plat ; π<sub>3</sub> permutation réversible de registres S<sub>4</sub> ; π<sub>4</sub> dualisation algébrique et échanges sans aléas de données), avec consensus strict ≥ 3/4.
3. **Supervision Latente Intermédiaire Sans Oracle (`src/model/loop_trm.py`)** : Extrait sans coût supplémentaire les états intermédiaires (s<sub>mid</sub>, α ∈ [0.3, 0.7]) aux frontières de découpage gagnantes pour superviser Y<sub>t<sub>mid</sub></sub> et {Y<sub>T-1</sub>, Y<sub>T</sub>} via la même tête autorégressive à 4 étapes.
4. **Compilation Équilibrée Reset-to-M<sub>0</sub> (`src/train/bootstrap_loop.py`)** : Réinitialise depuis M<sub>0</sub> à chaque tour sur 18 000 programmes non étiquetés (45 % nouveau / 25 % historique / 30 % ancres atomiques) avec arrêt anticipé sur 10 % de pseudo-validation (< 1.1 Go de VRAM).

## Résultats Principaux

Moyenne ± écart-type sur 3 graines (`42, 43, 44`) avec 18 000 programmes/tour (`Upper` sur la graine 42 ; H ≥ 4 sur squelettes OOD disjoints) :

| Méthode | H=1 EM (%) | H=2 EM (%) | H=2 pass@64 (%) | H=4 pass@64 (%) | Paire CF Eff. (%) ↑ | Faux Basculement Mort (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (Base Atomique) | 100.0 ± 0.0 | 6.2 ± 1.8 | 6.7 ± 0.9 | 0.0 ± 0.0 | 1.3 ± 0.6 | 24.5 ± 3.6 |
| B1 (Vote Majoritaire) | 96.6 ± 3.6 | 5.7 ± 1.2 | 7.5 ± 1.1 | 0.0 ± 0.0 | 1.3 ± 0.6 | 18.2 ± 4.7 |
| B2 (FlatGPT + HSB) | 97.7 ± 0.1 | 39.6 ± 3.6 | 59.3 ± 6.6 | 4.0 ± 1.9 | 5.2 ± 2.4 | 42.3 ± 5.5 |
| FlatGPT + Mid-Aux | 98.5 ± 0.4 | 52.1 ± 2.4 | 71.7 ± 0.6 | 8.2 ± 1.7 | 9.7 ± 4.1 | 35.3 ± 4.2 |
| Loop-HSB (sans Mid-Sup) | 96.9 ± 1.6 | 26.2 ± 3.0 | 50.2 ± 6.5 | 3.5 ± 2.2 | 1.5 ± 0.7 | 39.7 ± 6.3 |
| **Loop-HSB (Complet)** | **98.7 ± 0.8** | **29.2 ± 2.0** | **60.5 ± 5.8** | **5.8 ± 2.1** | **5.3 ± 1.7** | **21.7 ± 4.1** |
| Upper (Oracle) | 97.5† | 14.5† | 27.0† | 9.0† | 1.5† | 8.0† |

<sub>† Évalué sur la graine principale 42 ; toutes les autres lignes indiquent la moyenne ± écart-type sur les graines 42, 43 et 44.</sub>

Lors de l'audit sur H ∈ {2, 4} (B<sub>max</sub> = 1), le consensus homomorphique 2+2 fait passer M<sub>0</sub> de 3.75 % à **99.83 %** avec **100.00 %** de pureté (contre 4.31 % pour le vote majoritaire), réduisant les collisions d'erreurs de plus de 5 000x (κ<sub>uncond</sub> = 0.00014 contre 0.7782). Sur plusieurs tours, la pureté moyenne reste à **92.7 %** contre **1.4 %** pour B1.

<p align="center">
  <img src="../../paper/figures/fig4_error_decorrelation.png" alt="Décorrélation des erreurs et pureté" width="90%">
</p>

## Installation et Reproduction

```bash
git clone https://github.com/furuilon/loop-hsb.git
cd loop-hsb
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -v
python scripts/demo_inference.py --repo FURUILONG/loop-hsb-m-final
python -u run_experiments.py --seeds 42 43 44
python -m src.eval.plot_paper_figs
```

## Citation et Licence

- **Code et poids** : [Licence MIT](../../LICENSE).
- **Article, figures et données** : CC BY 4.0.

```bibtex
@article{fu2026loophsb,
  title   = {Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models},
  author  = {Fu, Ruilong},
  year    = {2026},
  url     = {https://github.com/furuilon/loop-hsb}
}
```
