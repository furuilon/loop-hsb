# Loop-HSB：面向微型循环模型的时空同态自举

<p align="center">
  <a href="../../README.md">English</a> |
  <strong>简体中文</strong> |
  <a href="README_zh-Hant.md">繁體中文</a> |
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

论文 *Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models* 的官方 PyTorch 实现。作者：**Ruilong Fu**（`furuilong2@gmail.com`）。

- **论文全文**：[paper/main.pdf](../../paper/main.pdf)（LaTeX 源码见 [`paper/main.tex`](../../paper/main.tex)）
- **模型权重**：[`FURUILONG/loop-hsb-m-final`](https://huggingface.co/FURUILONG/loop-hsb-m-final)（自举后的 `LoopTRM`，4.09M 参数）与 [`FURUILONG/loop-hsb-m0-atomic`](https://huggingface.co/FURUILONG/loop-hsb-m0-atomic)（单指令原子基座 M<sub>0</sub>）— [Hugging Face 模型合集](https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d)

<p align="center">
  <img src="../../paper/figures/fig1_method_overview.png" alt="Loop-HSB 框架总览" width="96%">
</p>

## 项目简介

一个仅含 4.09M 参数、权重共享的微型循环 Transformer，在仅接受单条原子指令语义预训练（H ≤ 1）后，能否在完全不借助外部验证器、解释器或教师模型的前提下自主拓展多步算法推理视野？

现有的无验证器自训练方法（如多数投票、熵最小化）在小模型面对分布外深度时会出现严重的相关错误坍塌：多次随机采样沿相同捷径出错，将幻觉投成高置信共识。**Loop-HSB** 在 65,536 状态的 Z<sub>16</sub><sup>4</sup> 寄存器虚拟机上通过四项核心组件打破这一瓶颈：

1. **静态 Oracle Air-Gap 防泄漏隔离（`src/tiny_vm/airgap.py`）**：运行前自动执行源码静态审计，确保 `vm_oracle.py` 绝不进入 `hsb_views.py` 与 `bootstrap_loop.py`；原子基座预训练严格限制在 H ≤ 1 且不含 `WHILE_NZ` 循环。
2. **无直推 2+2 异构同态视图（`src/tiny_vm/hsb_views.py`）**：沿 4 条代数结构互异且语义等价的路径执行无标签程序（π<sub>1</sub>, π<sub>2</sub> 错位切分 + 扁平 `IFNZ` 循环展开，并在 B<sub>max</sub> = 1 单切点时回退至第二组不同 S<sub>4</sub> 寄存器置换；π<sub>3</sub> 可逆 S<sub>4</sub> 寄存器置换；π<sub>4</sub> 代数对偶重写与无数据冒险相邻交换），仅接受 ≥ 3/4 共识伪标签。
3. **零执行器切点中间态潜空间监督（`src/model/loop_trm.py`）**：零额外算力直接从获胜顺序同态切分边界提取中间态 (s<sub>mid</sub>, α ∈ [0.3, 0.7])，复用同一个 4 步自回归读出头联合监督中间循环步 Y<sub>t<sub>mid</sub></sub> 与终态步 {Y<sub>T-1</sub>, Y<sub>T</sub>}。
4. **Reset-to-M<sub>0</sub> 均衡编译与锚点回放（`src/train/bootstrap_loop.py`）**：每轮从 M<sub>0</sub> 重新初始化，在 18,000 题/轮无标签池上按 45% 新前沿 / 25% 历史分层回放 / 30% 原子锚点混合训练，配合 10% 无标签伪验证早停，单卡 GPU（< 1.1 GB 显存）即可原生跑通。

## 核心实验结果

3 组随机种子（`42, 43, 44`）均值 ± 标准差（18,000 题/轮预算；`Upper` 为主种子 42 上界；H ≥ 4 使用零重叠 OOD 控制流骨架）：

| 方法 | H=1 EM (%) | H=2 EM (%) | H=2 pass@64 (%) | H=4 pass@64 (%) | 有效反事实成对准确率 (%) ↑ | 死分支误翻转率 (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0（原子基座） | 100.0 ± 0.0 | 6.2 ± 1.8 | 6.7 ± 0.9 | 0.0 ± 0.0 | 1.3 ± 0.6 | 24.5 ± 3.6 |
| B1（多数投票） | 96.6 ± 3.6 | 5.7 ± 1.2 | 7.5 ± 1.1 | 0.0 ± 0.0 | 1.3 ± 0.6 | 18.2 ± 4.7 |
| B2（FlatGPT + HSB） | 97.7 ± 0.1 | 39.6 ± 3.6 | 59.3 ± 6.6 | 4.0 ± 1.9 | 5.2 ± 2.4 | 42.3 ± 5.5 |
| FlatGPT + Mid-Aux | 98.5 ± 0.4 | 52.1 ± 2.4 | 71.7 ± 0.6 | 8.2 ± 1.7 | 9.7 ± 4.1 | 35.3 ± 4.2 |
| Loop-HSB（无中间态监督） | 96.9 ± 1.6 | 26.2 ± 3.0 | 50.2 ± 6.5 | 3.5 ± 2.2 | 1.5 ± 0.7 | 39.7 ± 6.3 |
| **Loop-HSB（完整版）** | **98.7 ± 0.8** | **29.2 ± 2.0** | **60.5 ± 5.8** | **5.8 ± 2.1** | **5.3 ± 1.7** | **21.7 ± 4.1** |
| Upper（Oracle） | 97.5† | 14.5† | 27.0† | 9.0† | 1.5† | 8.0† |

<sub>† 仅在主种子 42 上评测；其余各行均为种子 42、43、44 的均值 ± 标准差。</sub>

在未见过的 H ∈ {2, 4}（B<sub>max</sub> = 1）审计中，2+2 同态共识将 M<sub>0</sub> 从 3.75% 提升至 **99.83%**（伪标签纯度 **100.00%**，多数投票仅 4.31%），无条件错解碰撞率降低超过 **5,000 倍**（κ<sub>uncond</sub> = 0.00014 对比 0.7782）。多轮平均纯度保持 **92.7%**（多数投票崩塌至 **1.4%**）。

<p align="center">
  <img src="../../paper/figures/fig4_error_decorrelation.png" alt="错误去相关与多轮纯度" width="90%">
</p>

## 快速安装与复现

```bash
git clone https://github.com/furuilon/loop-hsb.git
cd loop-hsb
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 1. 运行全部 10 项单元测试与 Air-Gap 静态审计
pytest -v

# 2. 运行单通推理与 2+2 HSB 对比演示脚本
python scripts/demo_inference.py --repo FURUILONG/loop-hsb-m-final

# 3. 复现 3 种子基准实验并重新生成 6 张论文图
python -u run_experiments.py --seeds 42 43 44
python -m src.eval.plot_paper_figs
```

## 引用

```bibtex
@article{fu2026loophsb,
  title   = {Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models},
  author  = {Fu, Ruilong},
  year    = {2026},
  url     = {https://github.com/furuilon/loop-hsb}
}
```

## 开源协议

- **代码与模型权重**：遵循 [MIT License](../../LICENSE)。
- **论文正文、图表与评测数据**：遵循 Creative Commons Attribution 4.0 International (CC BY 4.0)。
