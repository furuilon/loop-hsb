# Loop-HSB：面向微型循環模型的時空同態自舉

<p align="center">
  <a href="../../README.md">English</a> |
  <a href="README_zh-Hans.md">简体中文</a> |
  <strong>繁體中文</strong> |
  <a href="README_ja.md">日本語</a> |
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

論文 *Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models* 的官方 PyTorch 實作。作者：**Ruilong Fu**（`furuilong2@gmail.com`）。

- **論文全文**：[paper/main.pdf](../../paper/main.pdf)（LaTeX 原始碼見 [`paper/main.tex`](../../paper/main.tex)）
- **模型權重**：[`FURUILONG/loop-hsb-m-final`](https://huggingface.co/FURUILONG/loop-hsb-m-final)（自舉後的 `LoopTRM`，4.09M 參數）與 [`FURUILONG/loop-hsb-m0-atomic`](https://huggingface.co/FURUILONG/loop-hsb-m0-atomic)（單指令原子基座 M<sub>0</sub>）— [Hugging Face 模型合集](https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d)

<p align="center">
  <img src="../../paper/figures/fig1_method_overview.png" alt="Loop-HSB 架構總覽" width="96%">
</p>

## 專案簡介

一個僅含 4.09M 參數、權重共享的微型循環 Transformer，在僅接受單條原子指令語意預訓練（H ≤ 1）後，能否在完全不依賴外部驗證器、直譯器或教師模型的情況下自主拓展多步演算法推理深度？

現有無驗證器自訓練方法（如多數投票、熵最小化）在小模型遭遇分佈外深度時會發生相關錯誤坍塌。**Loop-HSB** 在 65,536 狀態的 Z<sub>16</sub><sup>4</sup> 暫存器虛擬機上透過四項設計解決此問題：

1. **靜態 Oracle Air-Gap 防洩漏隔離（`src/tiny_vm/airgap.py`）**：執行前自動靜態掃描原始碼，保證 `vm_oracle.py` 絕不進入 `hsb_views.py` 與 `bootstrap_loop.py`。
2. **無直推 2+2 異構同態視圖（`src/tiny_vm/hsb_views.py`）**：沿四條代數結構互異且語意等價的路徑（π<sub>1</sub>, π<sub>2</sub> 錯位切分與扁平 `IFNZ` 迴圈展開；π<sub>3</sub> 可逆 S<sub>4</sub> 暫存器置換；π<sub>4</sub> 代數對偶重寫與無相依鄰近交換）求解，僅保留 ≥ 3/4 共識偽標籤。
3. **零執行器切點中間態潛空間監督（`src/model/loop_trm.py`）**：零額外算力直接自獲勝切分邊界擷取中間態 (s<sub>mid</sub>, α ∈ [0.3, 0.7])，以共享 4 步自回歸輸出頭同時監督中間步 Y<sub>t<sub>mid</sub></sub> 與終態步 {Y<sub>T-1</sub>, Y<sub>T</sub>}。
4. **Reset-to-M<sub>0</sub> 均衡編譯（`src/train/bootstrap_loop.py`）**：每輪自 M<sub>0</sub> 重新初始化，在 18,000 題/輪無標籤池上採 45% 新前沿 / 25% 歷史分層 / 30% 原子錨點回放與 10% 偽驗證提早停止，單張消費級 GPU（< 1.1 GB 顯存）即可完成。

## 核心實驗結果

3 組隨機種子（`42, 43, 44`）平均值 ± 標準差（18,000 題/輪；`Upper` 為主種子 42 上界；H ≥ 4 採零重疊 OOD 控制流骨架）：

| 方法 | H=1 EM (%) | H=2 EM (%) | H=2 pass@64 (%) | H=4 pass@64 (%) | 有效反事實成對準確率 (%) ↑ | 死分支誤翻轉率 (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0（原子基座） | 100.0 ± 0.0 | 6.2 ± 1.8 | 6.7 ± 0.9 | 0.0 ± 0.0 | 1.3 ± 0.6 | 24.5 ± 3.6 |
| B1（多數投票） | 96.6 ± 3.6 | 5.7 ± 1.2 | 7.5 ± 1.1 | 0.0 ± 0.0 | 1.3 ± 0.6 | 18.2 ± 4.7 |
| B2（FlatGPT + HSB） | 97.7 ± 0.1 | 39.6 ± 3.6 | 59.3 ± 6.6 | 4.0 ± 1.9 | 5.2 ± 2.4 | 42.3 ± 5.5 |
| FlatGPT + Mid-Aux | 98.5 ± 0.4 | 52.1 ± 2.4 | 71.7 ± 0.6 | 8.2 ± 1.7 | 9.7 ± 4.1 | 35.3 ± 4.2 |
| Loop-HSB（無中間態監督） | 96.9 ± 1.6 | 26.2 ± 3.0 | 50.2 ± 6.5 | 3.5 ± 2.2 | 1.5 ± 0.7 | 39.7 ± 6.3 |
| **Loop-HSB（完整版）** | **98.7 ± 0.8** | **29.2 ± 2.0** | **60.5 ± 5.8** | **5.8 ± 2.1** | **5.3 ± 1.7** | **21.7 ± 4.1** |
| Upper（Oracle） | 97.5† | 14.5† | 27.0† | 9.0† | 1.5† | 8.0† |

<sub>† 僅於主種子 42 評測；其餘各列均為種子 42、43、44 之平均值 ± 標準差。</sub>

於未知 H ∈ {2, 4}（B<sub>max</sub> = 1）稽核中，2+2 同態共識將 M<sub>0</sub> 自 3.75% 提升至 **99.83%**（偽標籤純度 **100.00%**，多數投票僅 4.31%），無條件錯解碰撞率降低逾 **5,000 倍**（κ<sub>uncond</sub> = 0.00014 對比 0.7782）；多輪平均純度達 **92.7%**（多數投票崩塌至 **1.4%**）。

<p align="center">
  <img src="../../paper/figures/fig4_error_decorrelation.png" alt="錯誤去相關與多輪純度" width="90%">
</p>

## 安裝與快速重現

```bash
git clone https://github.com/furuilon/loop-hsb.git
cd loop-hsb
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest -v
python scripts/demo_inference.py --repo FURUILONG/loop-hsb-m-final
python -u run_experiments.py --seeds 42 43 44
python -m src.eval.plot_paper_figs
```

## 引用與授權

- **程式碼與模型權重**：採 [MIT License](../../LICENSE)。
- **論文全文、圖表與評測數據**：採 CC BY 4.0 授權。

```bibtex
@article{fu2026loophsb,
  title   = {Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models},
  author  = {Fu, Ruilong},
  year    = {2026},
  url     = {https://github.com/furuilon/loop-hsb}
}
```
