# Loop-HSB: Пространственно-временной гомоморфный самобутстрэппинг для компактных рекуррентных моделей

<p align="center">
  <a href="../../README.md">English</a> |
  <a href="README_zh-Hans.md">简体中文</a> |
  <a href="README_zh-Hant.md">繁體中文</a> |
  <a href="README_ja.md">日本語</a> |
  <a href="README_ko.md">한국어</a> |
  <a href="README_es.md">Español</a> |
  <a href="README_fr.md">Français</a> |
  <a href="README_de.md">Deutsch</a> |
  <a href="README_pt.md">Português</a> |
  <strong>Русский</strong> |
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

Официальная реализация на PyTorch статьи **Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models** (автор: **Ruilong Fu**, `furuilong2@gmail.com`).

- **Статья**: [paper/main.pdf](../../paper/main.pdf) (исходники LaTeX: [`paper/main.tex`](../../paper/main.tex))
- **Веса моделей**: [`FURUILONG/loop-hsb-m-final`](https://huggingface.co/FURUILONG/loop-hsb-m-final) (`LoopTRM`, 4.09M параметров) и [`FURUILONG/loop-hsb-m0-atomic`](https://huggingface.co/FURUILONG/loop-hsb-m0-atomic) (атомарная база M<sub>0</sub>) — [Коллекция Hugging Face](https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d)

<p align="center">
  <img src="../../paper/figures/fig1_method_overview.png" alt="Обзор Loop-HSB" width="96%">
</p>

## Обзор

Способен ли рекуррентный трансформер с разделяемыми весами (4.09M параметров), предобученный исключительно на одиночных инструкциях (H ≤ 1), расширить горизонт алгоритмического рассуждения без внешнего верификатора, интерпретатора или модели-учителя?

Классические методы самообучения без верификатора (голосование большинства, минимизация энтропии) подвержены коллапсу коррелированных ошибок вне распределения. **Loop-HSB** решает эту проблему на детерминированной 4-регистровой виртуальной машине над Z<sub>16</sub><sup>4</sup> (65 536 состояний) за счет четырех компонентов:

1. **Статическая изоляция Oracle Air-Gap (`src/tiny_vm/airgap.py`)**: Статическая проверка гарантирует, что `vm_oracle.py` никогда не импортируется в `hsb_views.py` и `bootstrap_loop.py`.
2. **Гетерогенные гомоморфные представления 2+2 (`src/tiny_vm/hsb_views.py`)**: Выполнение неразмеченных программ по четырем алгебраически различным путям (π<sub>1</sub>, π<sub>2</sub> смещенные разбиения и плоское разворачивание `IFNZ`; π<sub>3</sub> обратимая перестановка регистров S<sub>4</sub>; π<sub>4</sub> алгебраическая дуализация и перестановка независимых инструкций) с консенсусом ≥ 3/4.
3. **Латентный надзор промежуточных состояний без оракула (`src/model/loop_trm.py`)**: Извлекает промежуточные состояния (s<sub>mid</sub>, α ∈ [0.3, 0.7]) на границах разбиения без дополнительных вычислений, обучая Y<sub>t<sub>mid</sub></sub> и {Y<sub>T-1</sub>, Y<sub>T</sub>} общей 4-шаговой авторегрессионной головой.
4. **Сбалансированная компиляция Reset-to-M<sub>0</sub> (`src/train/bootstrap_loop.py`)**: Сброс весов к M<sub>0</sub> в каждом раунде на 18 000 программах/раунд (45% новых / 25% истории / 30% атомарных якорей) и ранняя остановка по 10% псевдо-валидации (< 1.1 ГБ VRAM).

## Основные результаты

Среднее ± стандартное отклонение по 3 сидам (`42, 43, 44`), бюджет 18 000 программ/раунд (`Upper` на сиде 42; H ≥ 4 на непересекающихся OOD-скелетах):

| Метод | H=1 EM (%) | H=2 EM (%) | H=2 pass@64 (%) | H=4 pass@64 (%) | Эфф. CF-пары (%) ↑ | Ложн. перекл. (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (Атомарная база) | 100.0 ± 0.0 | 6.2 ± 1.8 | 6.7 ± 0.9 | 0.0 ± 0.0 | 1.3 ± 0.6 | 24.5 ± 3.6 |
| B1 (Голосование) | 96.6 ± 3.6 | 5.7 ± 1.2 | 7.5 ± 1.1 | 0.0 ± 0.0 | 1.3 ± 0.6 | 18.2 ± 4.7 |
| B2 (FlatGPT + HSB) | 97.7 ± 0.1 | 39.6 ± 3.6 | 59.3 ± 6.6 | 4.0 ± 1.9 | 5.2 ± 2.4 | 42.3 ± 5.5 |
| FlatGPT + Mid-Aux | 98.5 ± 0.4 | 52.1 ± 2.4 | 71.7 ± 0.6 | 8.2 ± 1.7 | 9.7 ± 4.1 | 35.3 ± 4.2 |
| Loop-HSB (без Mid-Sup) | 96.9 ± 1.6 | 26.2 ± 3.0 | 50.2 ± 6.5 | 3.5 ± 2.2 | 1.5 ± 0.7 | 39.7 ± 6.3 |
| **Loop-HSB (Полный)** | **98.7 ± 0.8** | **29.2 ± 2.0** | **60.5 ± 5.8** | **5.8 ± 2.1** | **5.3 ± 1.7** | **21.7 ± 4.1** |
| Upper (Оракул) | 97.5† | 14.5† | 27.0† | 9.0† | 1.5† | 8.0† |

<sub>† Оценено на основном сиде 42; во всех остальных строках указаны среднее ± стандартное отклонение по сидам 42, 43 и 44.</sub>

В аудите на H ∈ {2, 4} (B<sub>max</sub> = 1) консенсус 2+2 поднимает точность M<sub>0</sub> с 3.75% до **99.83%** при чистоте **100.00%** (против 4.31% у B1), снижая коллизии ошибок более чем в 5 000 раз (κ<sub>uncond</sub> = 0.00014 против 0.7782). За несколько раундов средняя чистота составляет **92.7%** против **1.4%** у B1.

<p align="center">
  <img src="../../paper/figures/fig4_error_decorrelation.png" alt="Декорреляция ошибок и чистота" width="90%">
</p>

## Установка и воспроизведение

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

## Цитирование и лицензия

- **Код и веса**: [Лицензия MIT](../../LICENSE).
- **Статья, графики и данные**: CC BY 4.0.

```bibtex
@article{fu2026loophsb,
  title   = {Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models},
  author  = {Fu, Ruilong},
  year    = {2026},
  url     = {https://github.com/furuilon/loop-hsb}
}
```
