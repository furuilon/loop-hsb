# Loop-HSB: Auto-Bootstrapping Homomórfico Espacio-Temporal para Modelos Recurrentes Pequeños

<p align="center">
  <a href="../../README.md">English</a> |
  <a href="README_zh-Hans.md">简体中文</a> |
  <a href="README_zh-Hant.md">繁體中文</a> |
  <a href="README_ja.md">日本語</a> |
  <a href="README_ko.md">한국어</a> |
  <strong>Español</strong> |
  <a href="README_fr.md">Français</a> |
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

Implementación oficial en PyTorch de **Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models** por **Ruilong Fu** (`furuilong2@gmail.com`).

- **Artículo**: [paper/main.pdf](../../paper/main.pdf) (código fuente LaTeX en [`paper/main.tex`](../../paper/main.tex))
- **Pesos del modelo**: [`FURUILONG/loop-hsb-m-final`](https://huggingface.co/FURUILONG/loop-hsb-m-final) (`LoopTRM` de 4.09M parámetros) y [`FURUILONG/loop-hsb-m0-atomic`](https://huggingface.co/FURUILONG/loop-hsb-m0-atomic) (base atómica M<sub>0</sub>) — [Colección en Hugging Face](https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d)

<p align="center">
  <img src="../../paper/figures/fig1_method_overview.png" alt="Resumen de Loop-HSB" width="96%">
</p>

## Descripción General

¿Puede un Transformer recurrente con pesos compartidos de 4.09M parámetros, preentrenado exclusivamente en semántica de una sola instrucción (H ≤ 1), ampliar su horizonte de razonamiento algorítmico sin ningún verificador externo, intérprete ni modelo maestro?

Los métodos estándar de autoentrenamiento sin verificador (voto mayoritario, minimización de entropía) sufren colapso por errores correlacionados fuera de distribución. **Loop-HSB** supera este límite en una máquina virtual determinista de 4 registros sobre Z<sub>16</sub><sup>4</sup> (65,536 estados) mediante cuatro componentes:

1. **Aislamiento Estático Oracle Air-Gap (`src/tiny_vm/airgap.py`)**: Verifica automáticamente que `vm_oracle.py` nunca sea importado en `hsb_views.py` ni `bootstrap_loop.py`.
2. **Vistas Homomórficas Heterogéneas 2+2 (`src/tiny_vm/hsb_views.py`)**: Evalúa programas sin etiquetas en cuatro grafos algebraicamente distintos (π<sub>1</sub>, π<sub>2</sub> cortes escalonados con desenrollado plano `IFNZ`; π<sub>3</sub> permutación reversible de registros S<sub>4</sub>; π<sub>4</sub> dualización algebraica e intercambios sin riesgos de datos), aceptando solo consenso ≥ 3/4.
3. **Supervisión Latente de Punto Medio Sin Oráculo (`src/model/loop_trm.py`)**: Extrae estados intermedios (s<sub>mid</sub>, α ∈ [0.3, 0.7]) directamente desde los límites de descomposición ganadores sin cómputo adicional, supervisando Y<sub>t<sub>mid</sub></sub> y {Y<sub>T-1</sub>, Y<sub>T</sub>} con la misma cabeza autorregresiva de 4 pasos.
4. **Compilación Equilibrada Reset-to-M<sub>0</sub> (`src/train/bootstrap_loop.py`)**: Recompila cada ronda desde M<sub>0</sub> con 18,000 programas sin etiquetas/ronda (45% frontera nueva / 25% historial / 30% anclas atómicas) y parada temprana con 10% de pseudo-validación (< 1.1 GB de VRAM).

## Resultados Principales

Media ± desviación estándar en 3 semillas (`42, 43, 44`) con 18,000 programas/ronda (`Upper` en semilla 42; H ≥ 4 en esqueletos OOD disjuntos):

| Método | H=1 EM (%) | H=2 EM (%) | H=2 pass@64 (%) | H=4 pass@64 (%) | Par CF Efectivo (%) ↑ | Falso Giro Muerto (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (Base Atómica) | 100.0 ± 0.0 | 6.2 ± 1.8 | 6.7 ± 0.9 | 0.0 ± 0.0 | 1.3 ± 0.6 | 24.5 ± 3.6 |
| B1 (Voto Mayoritario) | 96.6 ± 3.6 | 5.7 ± 1.2 | 7.5 ± 1.1 | 0.0 ± 0.0 | 1.3 ± 0.6 | 18.2 ± 4.7 |
| B2 (FlatGPT + HSB) | 97.7 ± 0.1 | 39.6 ± 3.6 | 59.3 ± 6.6 | 4.0 ± 1.9 | 5.2 ± 2.4 | 42.3 ± 5.5 |
| FlatGPT + Mid-Aux | 98.5 ± 0.4 | 52.1 ± 2.4 | 71.7 ± 0.6 | 8.2 ± 1.7 | 9.7 ± 4.1 | 35.3 ± 4.2 |
| Loop-HSB (sin Mid-Sup) | 96.9 ± 1.6 | 26.2 ± 3.0 | 50.2 ± 6.5 | 3.5 ± 2.2 | 1.5 ± 0.7 | 39.7 ± 6.3 |
| **Loop-HSB (Completo)** | **98.7 ± 0.8** | **29.2 ± 2.0** | **60.5 ± 5.8** | **5.8 ± 2.1** | **5.3 ± 1.7** | **21.7 ± 4.1** |
| Upper (Oráculo) | 97.5† | 14.5† | 27.0† | 9.0† | 1.5† | 8.0† |

<sub>† Evaluado en la semilla principal 42; el resto de las filas muestran media ± desviación estándar sobre las semillas 42, 43 y 44.</sub>

En la auditoría sobre H ∈ {2, 4} (B<sub>max</sub> = 1), el consenso homomórfico 2+2 eleva M<sub>0</sub> de 3.75% a **99.83%** con **100.00%** de pureza (frente a 4.31% del voto mayoritario), reduciendo las colisiones de error en más de 5,000x (κ<sub>uncond</sub> = 0.00014 vs. 0.7782). En múltiples rondas mantiene **92.7%** de pureza media frente al **1.4%** de B1.

<p align="center">
  <img src="../../paper/figures/fig4_error_decorrelation.png" alt="Descorrelación de errores y pureza" width="90%">
</p>

## Instalación y Reproducción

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

## Citación y Licencia

- **Código y pesos**: [Licencia MIT](../../LICENSE).
- **Artículo, figuras y datos**: CC BY 4.0.

```bibtex
@article{fu2026loophsb,
  title   = {Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models},
  author  = {Fu, Ruilong},
  year    = {2026},
  url     = {https://github.com/furuilon/loop-hsb}
}
```
