# Loop-HSB: 微小リカレントモデルのための時空間準同型セルフブートストラッピング

<p align="center">
  <a href="../../README.md">English</a> |
  <a href="README_zh-Hans.md">简体中文</a> |
  <a href="README_zh-Hant.md">繁體中文</a> |
  <strong>日本語</strong> |
  <a href="README_ko.md">한국어</a> |
  <a href="README_es.md">Español</a> |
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

論文 *Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models* の公式 PyTorch 実装です。著者：**Ruilong Fu**（`furuilong2@gmail.com`）。

- **論文 PDF**：[paper/main.pdf](../../paper/main.pdf)（LaTeX ソース：[`paper/main.tex`](../../paper/main.tex)）
- **学習済み重み**：[`FURUILONG/loop-hsb-m-final`](https://huggingface.co/FURUILONG/loop-hsb-m-final)（ブートストラップ済み `LoopTRM`、4.09M パラメータ）および [`FURUILONG/loop-hsb-m0-atomic`](https://huggingface.co/FURUILONG/loop-hsb-m0-atomic)（単一命令ベースモデル M<sub>0</sub>）— [Hugging Face Collection](https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d)

<p align="center">
  <img src="../../paper/figures/fig1_method_overview.png" alt="Loop-HSB 概要図" width="96%">
</p>

## 概要

単一命令（H ≤ 1）の実行意味論のみで事前学習された 4.09M パラメータの重み共有型リカレント Transformer は、外部検証器・インタプリタ・教師モデルを一切使わずに、自身のアルゴリズム推論ステップ数を拡張できるでしょうか？

従来の検証器なし自己学習（多数決やエントロピー最小化）は分布外（OOD）の深さで相関誤り崩壊を起こします。**Loop-HSB** は 65,536 状態の Z<sub>16</sub><sup>4</sup> レジスタ仮想マシン上で、4 つの仕組みによりこの限界を突破します：

1. **静的 Oracle Air-Gap（`src/tiny_vm/airgap.py`）**：学習実行前に静的解析を行い、`hsb_views.py` と `bootstrap_loop.py` が `vm_oracle.py` を一切参照しないことを保証します。
2. **Direct-Free 2+2 異種準同型ビュー（`src/tiny_vm/hsb_views.py`）**：4 つの代数的に異なる意味保存グラフ（π<sub>1</sub>, π<sub>2</sub> ずらし分割とフラット `IFNZ` 展開、π<sub>3</sub> 可逆 S<sub>4</sub> レジスタ置換、π<sub>4</sub> 代数双対書き換えとハザードなし命令交換）で実行し、≥ 3/4 合意の疑似ラベルのみを採用します。
3. **検証器なし中間状態潜在教師あり学習（`src/model/loop_trm.py`）**：合意した順序保存分割境界から追加計算コストなしで中間状態 (s<sub>mid</sub>, α ∈ [0.3, 0.7]) を抽出し、共通の 4 ステップ自己回帰ヘッドで Y<sub>t<sub>mid</sub></sub> と {Y<sub>T-1</sub>, Y<sub>T</sub>} を同時学習します。
4. **Reset-to-M<sub>0</sub> バランス再コンパイル（`src/train/bootstrap_loop.py`）**：各ラウンドで M<sub>0</sub> から重みを初期化し、18,000 問/ラウンド（新規 45% / 履歴 25% / 原子アンカー 30%）と 10% 疑似検証早期終了で学習します（ピーク VRAM < 1.1 GB）。

## 主な実験結果

3 シード（`42, 43, 44`）の平均 ± 標準偏差（18,000 問/ラウンド条件、`Upper` はシード 42、H ≥ 4 は分離 OOD 制御フロー骨格）：

| 手法 | H=1 EM (%) | H=2 EM (%) | H=2 pass@64 (%) | H=4 pass@64 (%) | 有効反事実ペア精度 (%) ↑ | 非有効分岐誤反転率 (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (Atomic Base) | 100.0 ± 0.0 | 6.2 ± 1.8 | 6.7 ± 0.9 | 0.0 ± 0.0 | 1.3 ± 0.6 | 24.5 ± 3.6 |
| B1 (Majority Voting) | 96.6 ± 3.6 | 5.7 ± 1.2 | 7.5 ± 1.1 | 0.0 ± 0.0 | 1.3 ± 0.6 | 18.2 ± 4.7 |
| B2 (FlatGPT + HSB) | 97.7 ± 0.1 | 39.6 ± 3.6 | 59.3 ± 6.6 | 4.0 ± 1.9 | 5.2 ± 2.4 | 42.3 ± 5.5 |
| FlatGPT + Mid-Aux | 98.5 ± 0.4 | 52.1 ± 2.4 | 71.7 ± 0.6 | 8.2 ± 1.7 | 9.7 ± 4.1 | 35.3 ± 4.2 |
| Loop-HSB (w/o Mid-Sup) | 96.9 ± 1.6 | 26.2 ± 3.0 | 50.2 ± 6.5 | 3.5 ± 2.2 | 1.5 ± 0.7 | 39.7 ± 6.3 |
| **Loop-HSB (Full)** | **98.7 ± 0.8** | **29.2 ± 2.0** | **60.5 ± 5.8** | **5.8 ± 2.1** | **5.3 ± 1.7** | **21.7 ± 4.1** |
| Upper (Oracle) | 97.5† | 14.5† | 27.0† | 9.0† | 1.5† | 8.0† |

<sub>† 主シード 42 で評価；その他の行はすべてシード 42・43・44 の平均 ± 標準偏差を示します。</sub>

未知の H ∈ {2, 4}（B<sub>max</sub> = 1）監査では、2+2 準同型合意が M<sub>0</sub> の直接正答率 3.75% を **99.83%**（疑似ラベル純度 **100.00%**、多数決は 4.31%）へ向上させ、無条件誤答衝突率を 5,000 倍以上低減しました（κ<sub>uncond</sub> = 0.00014 対 0.7782）。複数ラウンド平均純度は **92.7%**（多数決は **1.4%** へ崩壊）です。

<p align="center">
  <img src="../../paper/figures/fig4_error_decorrelation.png" alt="誤り非相関化と純度" width="90%">
</p>

## インストールと実行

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

## 引用とライセンス

- **コードおよびモデル重み**：[MIT License](../../LICENSE)
- **論文・図表・評価データ**：CC BY 4.0

```bibtex
@article{fu2026loophsb,
  title   = {Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models},
  author  = {Fu, Ruilong},
  year    = {2026},
  url     = {https://github.com/furuilon/loop-hsb}
}
```
