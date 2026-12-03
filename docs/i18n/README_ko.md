# Loop-HSB: 초소형 순환 모델을 위한 시공간 준동형 자기 부트스트래핑

<p align="center">
  <a href="../../README.md">English</a> |
  <a href="README_zh-Hans.md">简体中文</a> |
  <a href="README_zh-Hant.md">繁體中文</a> |
  <a href="README_ja.md">日本語</a> |
  <strong>한국어</strong> |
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

논문 *Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models*의 공식 PyTorch 구현입니다. 저자: **Ruilong Fu** (`furuilong2@gmail.com`).

- **논문**: [paper/main.pdf](../../paper/main.pdf) (LaTeX 소스: [`paper/main.tex`](../../paper/main.tex))
- **모델 가중치**: [`FURUILONG/loop-hsb-m-final`](https://huggingface.co/FURUILONG/loop-hsb-m-final) (부트스트래핑된 `LoopTRM`, 4.09M 파라미터) 및 [`FURUILONG/loop-hsb-m0-atomic`](https://huggingface.co/FURUILONG/loop-hsb-m0-atomic) (단일 명령어 기본 모델 M<sub>0</sub>) — [Hugging Face Collection](https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d)

<p align="center">
  <img src="../../paper/figures/fig1_method_overview.png" alt="Loop-HSB 개요" width="96%">
</p>

## 개요

단일 명령어 실행 의미론(H ≤ 1)만으로 사전 학습된 4.09M 파라미터 가중치 공유 순환 Transformer가 외부 검증기, 인터프리터 또는 교사 모델 없이 스스로 다단계 알고리즘 추론 깊이를 확장할 수 있을까요?

다수결 투표나 엔트로피 최소화 같은 기존 무검증 자기 학습 기법은 분포 외(OOD) 깊이에서 상관 오류 붕괴에 빠집니다. **Loop-HSB**는 65,536 상태의 Z<sub>16</sub><sup>4</sup> 레지스터 가상 머신 위에서 네 가지 요소로 이를 극복합니다:

1. **정적 Oracle Air-Gap (`src/tiny_vm/airgap.py`)**: 실행 전 정적 코드 감사를 통해 `hsb_views.py`와 `bootstrap_loop.py`가 `vm_oracle.py`를 절대 참조하지 않음을 보장합니다.
2. **Direct-Free 2+2 이질 준동형 뷰 (`src/tiny_vm/hsb_views.py`)**: 네 개의 대수적으로 상이한 의미 보존 경로(π<sub>1</sub>, π<sub>2</sub> 엇갈린 분할 및 평탄 `IFNZ` 루프 전개, π<sub>3</sub> 가역 S<sub>4</sub> 레지스터 순열, π<sub>4</sub> 대수 쌍대 치환 및 무위험 인접 교환)에서 ≥ 3/4 합의된 의사 레이블만 채택합니다.
3. **무오라클 중간점 잠재 감독 (`src/model/loop_trm.py`)**: 추가 연산 없이 합의된 분할 경계에서 중간 상태 (s<sub>mid</sub>, α ∈ [0.3, 0.7])를 추출해 공유 4단계 자기회귀 헤드로 Y<sub>t<sub>mid</sub></sub>와 {Y<sub>T-1</sub>, Y<sub>T</sub>}를 함께 학습합니다.
4. **Reset-to-M<sub>0</sub> 균형 재컴파일 (`src/train/bootstrap_loop.py`)**: 라운드당 18,000개 비레이블 프로그램(신규 45% / 이력 25% / 원자 앵커 30%)과 10% 의사 검증 조기 종료로 단일 소비자 GPU(< 1.1 GB VRAM)에서 학습합니다.

## 주요 결과

3개 시드(`42, 43, 44`) 평균 ± 표준편차 (18,000 프로그램/라운드, `Upper`는 시드 42, H ≥ 4는 분리된 OOD 제어 흐름 골격):

| 방법 | H=1 EM (%) | H=2 EM (%) | H=2 pass@64 (%) | H=4 pass@64 (%) | 유효 반사실 쌍 정확도 (%) ↑ | 비유효 분기 오반전율 (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (Atomic Base) | 100.0 ± 0.0 | 6.2 ± 1.8 | 6.7 ± 0.9 | 0.0 ± 0.0 | 1.3 ± 0.6 | 24.5 ± 3.6 |
| B1 (Majority Voting) | 96.6 ± 3.6 | 5.7 ± 1.2 | 7.5 ± 1.1 | 0.0 ± 0.0 | 1.3 ± 0.6 | 18.2 ± 4.7 |
| B2 (FlatGPT + HSB) | 97.7 ± 0.1 | 39.6 ± 3.6 | 59.3 ± 6.6 | 4.0 ± 1.9 | 5.2 ± 2.4 | 42.3 ± 5.5 |
| FlatGPT + Mid-Aux | 98.5 ± 0.4 | 52.1 ± 2.4 | 71.7 ± 0.6 | 8.2 ± 1.7 | 9.7 ± 4.1 | 35.3 ± 4.2 |
| Loop-HSB (w/o Mid-Sup) | 96.9 ± 1.6 | 26.2 ± 3.0 | 50.2 ± 6.5 | 3.5 ± 2.2 | 1.5 ± 0.7 | 39.7 ± 6.3 |
| **Loop-HSB (Full)** | **98.7 ± 0.8** | **29.2 ± 2.0** | **60.5 ± 5.8** | **5.8 ± 2.1** | **5.3 ± 1.7** | **21.7 ± 4.1** |
| Upper (Oracle) | 97.5† | 14.5† | 27.0† | 9.0† | 1.5† | 8.0† |

<sub>† 기본 시드 42에서 평가되었으며, 나머지 행은 모두 시드 42, 43, 44의 평균 ± 표준편차입니다.</sub>

미학습 H ∈ {2, 4} (B<sub>max</sub> = 1) 감사에서 2+2 준동형 합의는 M<sub>0</sub>의 직접 정확도 3.75%를 **99.83%**(순도 **100.00%**, 다수결 4.31%)로 끌어올리고 무조건 오답 충돌률을 5,000배 이상 낮췄습니다(κ<sub>uncond</sub> = 0.00014 vs. 0.7782). 다중 라운드 평균 순도는 **92.7%**(다수결 **1.4%**)입니다.

<p align="center">
  <img src="../../paper/figures/fig4_error_decorrelation.png" alt="오류 비상관화 및 순도" width="90%">
</p>

## 설치 및 빠른 실행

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

## 인용 및 라이선스

- **코드 및 모델 가중치**: [MIT License](../../LICENSE)
- **논문, 그림 및 벤치마크 결과**: CC BY 4.0

```bibtex
@article{fu2026loophsb,
  title   = {Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models},
  author  = {Fu, Ruilong},
  year    = {2026},
  url     = {https://github.com/furuilon/loop-hsb}
}
```
