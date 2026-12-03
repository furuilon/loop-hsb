# Loop-HSB: Raum-Zeitliches Homomorphes Self-Bootstrapping für Kompakte Rekurrente Modelle

<p align="center">
  <a href="../../README.md">English</a> |
  <a href="README_zh-Hans.md">简体中文</a> |
  <a href="README_zh-Hant.md">繁體中文</a> |
  <a href="README_ja.md">日本語</a> |
  <a href="README_ko.md">한국어</a> |
  <a href="README_es.md">Español</a> |
  <a href="README_fr.md">Français</a> |
  <strong>Deutsch</strong> |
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

Offizielle PyTorch-Implementierung von **Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models** von **Ruilong Fu** (`furuilong2@gmail.com`).

- **Paper**: [paper/main.pdf](../../paper/main.pdf) (LaTeX-Quelle in [`paper/main.tex`](../../paper/main.tex))
- **Modellgewichte**: [`FURUILONG/loop-hsb-m-final`](https://huggingface.co/FURUILONG/loop-hsb-m-final) (`LoopTRM`, 4.09M Parameter) und [`FURUILONG/loop-hsb-m0-atomic`](https://huggingface.co/FURUILONG/loop-hsb-m0-atomic) (atomare Basis M<sub>0</sub>) — [Hugging Face Collection](https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d)

<p align="center">
  <img src="../../paper/figures/fig1_method_overview.png" alt="Loop-HSB Übersicht" width="96%">
</p>

## Überblick

Kann ein rekurrentes Transformer-Modell mit geteilten Gewichten und 4.09M Parametern, das ausschließlich auf Einzelinstruktionen (H ≤ 1) vortrainiert wurde, seinen algorithmischen Ausführungshorizont ganz ohne externen Verifizierer, Interpreter oder Lehrermodell erweitern?

Herkömmliche verifiziererfreie Selbsttrainingsmethoden wie Mehrheitsabstimmung oder Entropieminimierung leiden unter korreliertem Fehlerkollaps außerhalb der Trainingsverteilung. **Loop-HSB** überwindet dies auf einer deterministischen 4-Register-VM über Z<sub>16</sub><sup>4</sup> (65.536 Zustände) mit vier Kernbausteinen:

1. **Statische Oracle Air-Gap (`src/tiny_vm/airgap.py`)**: Automatische Quellcode-Prüfung stellt sicher, dass `vm_oracle.py` niemals in `hsb_views.py` oder `bootstrap_loop.py` importiert wird.
2. **Direktfreie 2+2 Heterogene Homomorphe Ansichten (`src/tiny_vm/hsb_views.py`)**: Wertet ungelabelte Programme über vier algebraisch verschiedene semantikerhaltende Pfade aus (π<sub>1</sub>, π<sub>2</sub> versetzte Schnitte mit flachem `IFNZ`-Unrolling; π<sub>3</sub> reversible S<sub>4</sub>-Registerpermutation; π<sub>4</sub> algebraische Dualisierung und konfliktfreie Vertauschungen) und akzeptiert nur ≥ 3/4-Konsens.
3. **Orakelfreie Mittelpunkt-Latent-Supervision (`src/model/loop_trm.py`)**: Extrahiert ohne Zusatzkosten Zwischenzustände (s<sub>mid</sub>, α ∈ [0.3, 0.7]) an erfolgreichen Schnittgrenzen und überwacht Y<sub>t<sub>mid</sub></sub> sowie {Y<sub>T-1</sub>, Y<sub>T</sub>} über denselben 4-Schritt-Ausgabekopf.
4. **Reset-to-M<sub>0</sub> Balancierte Kompilierung (`src/train/bootstrap_loop.py`)**: Startet jede Runde sauber von M<sub>0</sub> mit 18.000 ungelabelten Programmen/Runde (45 % neu / 25 % Verlauf / 30 % atomare Anker) und 10 % Pseudo-Validierung (< 1.1 GB VRAM).

## Hauptergebnisse

Mittelwert ± Standardabweichung über 3 Seeds (`42, 43, 44`) bei 18.000 Programmen/Runde (`Upper` auf Seed 42; H ≥ 4 auf disjunkten OOD-Skeletten):

| Methode | H=1 EM (%) | H=2 EM (%) | H=2 pass@64 (%) | H=4 pass@64 (%) | Eff. CF-Paar (%) ↑ | Dead False-Flip (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (Atomare Basis) | 100.0 ± 0.0 | 6.2 ± 1.8 | 6.7 ± 0.9 | 0.0 ± 0.0 | 1.3 ± 0.6 | 24.5 ± 3.6 |
| B1 (Mehrheitsvotum) | 96.6 ± 3.6 | 5.7 ± 1.2 | 7.5 ± 1.1 | 0.0 ± 0.0 | 1.3 ± 0.6 | 18.2 ± 4.7 |
| B2 (FlatGPT + HSB) | 97.7 ± 0.1 | 39.6 ± 3.6 | 59.3 ± 6.6 | 4.0 ± 1.9 | 5.2 ± 2.4 | 42.3 ± 5.5 |
| FlatGPT + Mid-Aux | 98.5 ± 0.4 | 52.1 ± 2.4 | 71.7 ± 0.6 | 8.2 ± 1.7 | 9.7 ± 4.1 | 35.3 ± 4.2 |
| Loop-HSB (ohne Mid-Sup) | 96.9 ± 1.6 | 26.2 ± 3.0 | 50.2 ± 6.5 | 3.5 ± 2.2 | 1.5 ± 0.7 | 39.7 ± 6.3 |
| **Loop-HSB (Vollständig)** | **98.7 ± 0.8** | **29.2 ± 2.0** | **60.5 ± 5.8** | **5.8 ± 2.1** | **5.3 ± 1.7** | **21.7 ± 4.1** |
| Upper (Orakel) | 97.5† | 14.5† | 27.0† | 9.0† | 1.5† | 8.0† |

<sub>† Ausgewertet auf dem primären Seed 42; alle übrigen Zeilen zeigen Mittelwert ± Standardabweichung über die Seeds 42, 43 und 44.</sub>

Im Audit auf H ∈ {2, 4} (B<sub>max</sub> = 1) steigert der 2+2-Konsens M<sub>0</sub> von 3.75 % auf **99.83 %** bei **100.00 %** Reinheit (gegenüber 4.31 % bei B1) und senkt Fehlerkollisionen um mehr als das 5.000-Fache (κ<sub>uncond</sub> = 0.00014 vs. 0.7782). Über mehrere Runden hält Loop-HSB **92.7 %** Reinheit gegenüber **1.4 %** bei B1.

<p align="center">
  <img src="../../paper/figures/fig4_error_decorrelation.png" alt="Fehlerdekorrelation und Reinheit" width="90%">
</p>

## Installation und Reproduktion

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

## Zitierung und Lizenz

- **Code und Gewichte**: [MIT-Lizenz](../../LICENSE).
- **Paper, Abbildungen und Daten**: CC BY 4.0.

```bibtex
@article{fu2026loophsb,
  title   = {Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models},
  author  = {Fu, Ruilong},
  year    = {2026},
  url     = {https://github.com/furuilon/loop-hsb}
}
```
