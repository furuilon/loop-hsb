# Loop-HSB: Auto-Bootstrapping Homomórfico Espaço-Temporal para Pequenos Modelos Recorrentes

<p align="center">
  <a href="../../README.md">English</a> |
  <a href="README_zh-Hans.md">简体中文</a> |
  <a href="README_zh-Hant.md">繁體中文</a> |
  <a href="README_ja.md">日本語</a> |
  <a href="README_ko.md">한국어</a> |
  <a href="README_es.md">Español</a> |
  <a href="README_fr.md">Français</a> |
  <a href="README_de.md">Deutsch</a> |
  <strong>Português</strong> |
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

Implementação oficial em PyTorch de **Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models** por **Ruilong Fu** (`furuilong2@gmail.com`).

- **Artigo**: [paper/main.pdf](../../paper/main.pdf) (fonte LaTeX em [`paper/main.tex`](../../paper/main.tex))
- **Pesos do modelo**: [`FURUILONG/loop-hsb-m-final`](https://huggingface.co/FURUILONG/loop-hsb-m-final) (`LoopTRM`, 4.09M parâmetros) e [`FURUILONG/loop-hsb-m0-atomic`](https://huggingface.co/FURUILONG/loop-hsb-m0-atomic) (base atômica M<sub>0</sub>) — [Coleção no Hugging Face](https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d)

<p align="center">
  <img src="../../paper/figures/fig1_method_overview.png" alt="Visão geral do Loop-HSB" width="96%">
</p>

## Visão Geral

Um Transformer recorrente com pesos compartilhados de 4.09M parâmetros, pré-treinado apenas em instruções individuais (H ≤ 1), consegue expandir seu horizonte de raciocínio algorítmico sem verificador externo, interpretador ou modelo professor?

Métodos tradicionais de auto-treinamento sem verificador (voto majoritário, minimização de entropia) sofrem colapso por erros correlacionados fora de distribuição. O **Loop-HSB** supera esse limite em uma máquina virtual determinística de 4 registradores em Z<sub>16</sub><sup>4</sup> (65.536 estados) com quatro pilares:

1. **Isolamento Estático Oracle Air-Gap (`src/tiny_vm/airgap.py`)**: Verifica estaticamente que `vm_oracle.py` nunca é importado em `hsb_views.py` nem em `bootstrap_loop.py`.
2. **Visões Homomórficas Heterogêneas 2+2 (`src/tiny_vm/hsb_views.py`)**: Executa programas sem rótulo em quatro grafos algebricamente distintos (π<sub>1</sub>, π<sub>2</sub> cortes alternados e desenrolamento plano `IFNZ`; π<sub>3</sub> permutação reversível S<sub>4</sub>; π<sub>4</sub> dualização algébrica e trocas sem conflito de dados), aceitando apenas consenso ≥ 3/4.
3. **Supervisão Latente de Ponto Médio Sem Oráculo (`src/model/loop_trm.py`)**: Extrai estados intermediários (s<sub>mid</sub>, α ∈ [0.3, 0.7]) sem custo extra a partir das fronteiras vencedoras, supervisionando Y<sub>t<sub>mid</sub></sub> e {Y<sub>T-1</sub>, Y<sub>T</sub>} pela mesma cabeça autorregressiva de 4 passos.
4. **Compilação Equilibrada Reset-to-M<sub>0</sub> (`src/train/bootstrap_loop.py`)**: Reinicializa a partir de M<sub>0</sub> a cada rodada com 18.000 programas/rodada (45% novo / 25% histórico / 30% âncoras atômicas) e parada antecipada com 10% de pseudo-validação (< 1.1 GB de VRAM).

## Resultados Principais

Média ± desvio padrão em 3 sementes (`42, 43, 44`) com 18.000 programas/rodada (`Upper` na semente 42; H ≥ 4 em esqueletos OOD disjuntos):

| Método | H=1 EM (%) | H=2 EM (%) | H=2 pass@64 (%) | H=4 pass@64 (%) | Par CF Efetivo (%) ↑ | Falso Flip Morto (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (Base Atômica) | 100.0 ± 0.0 | 6.2 ± 1.8 | 6.7 ± 0.9 | 0.0 ± 0.0 | 1.3 ± 0.6 | 24.5 ± 3.6 |
| B1 (Voto Majoritário) | 96.6 ± 3.6 | 5.7 ± 1.2 | 7.5 ± 1.1 | 0.0 ± 0.0 | 1.3 ± 0.6 | 18.2 ± 4.7 |
| B2 (FlatGPT + HSB) | 97.7 ± 0.1 | 39.6 ± 3.6 | 59.3 ± 6.6 | 4.0 ± 1.9 | 5.2 ± 2.4 | 42.3 ± 5.5 |
| FlatGPT + Mid-Aux | 98.5 ± 0.4 | 52.1 ± 2.4 | 71.7 ± 0.6 | 8.2 ± 1.7 | 9.7 ± 4.1 | 35.3 ± 4.2 |
| Loop-HSB (sem Mid-Sup) | 96.9 ± 1.6 | 26.2 ± 3.0 | 50.2 ± 6.5 | 3.5 ± 2.2 | 1.5 ± 0.7 | 39.7 ± 6.3 |
| **Loop-HSB (Completo)** | **98.7 ± 0.8** | **29.2 ± 2.0** | **60.5 ± 5.8** | **5.8 ± 2.1** | **5.3 ± 1.7** | **21.7 ± 4.1** |
| Upper (Oráculo) | 97.5† | 14.5† | 27.0† | 9.0† | 1.5† | 8.0† |

<sub>† Avaliado na semente principal 42; todas as demais linhas reportam média ± desvio padrão nas sementes 42, 43 e 44.</sub>

Na auditoria em H ∈ {2, 4} (B<sub>max</sub> = 1), o consenso homomórfico 2+2 eleva M<sub>0</sub> de 3.75% para **99.83%** com **100.00%** de pureza (contra 4.31% de B1), reduzindo colisões de erro em mais de 5.000x (κ<sub>uncond</sub> = 0.00014 vs. 0.7782). Em múltiplas rodadas mantém **92.7%** de pureza média contra **1.4%** de B1.

<p align="center">
  <img src="../../paper/figures/fig4_error_decorrelation.png" alt="Descorrelação de erros e pureza" width="90%">
</p>

## Instalação e Reprodução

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

## Citação e Licença

- **Código e pesos**: [Licença MIT](../../LICENSE).
- **Artigo, figuras e dados**: CC BY 4.0.

```bibtex
@article{fu2026loophsb,
  title   = {Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models},
  author  = {Fu, Ruilong},
  year    = {2026},
  url     = {https://github.com/furuilon/loop-hsb}
}
```
