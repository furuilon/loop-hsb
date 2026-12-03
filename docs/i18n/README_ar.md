<div dir="rtl">

# Loop-HSB: التمهيد الذاتي التماثلي الزمكاني للنماذج التكرارية الصغيرة

<p align="center" dir="ltr">
  <a href="../../README.md">English</a> |
  <a href="README_zh-Hans.md">简体中文</a> |
  <a href="README_zh-Hant.md">繁體中文</a> |
  <a href="README_ja.md">日本語</a> |
  <a href="README_ko.md">한국어</a> |
  <a href="README_es.md">Español</a> |
  <a href="README_fr.md">Français</a> |
  <a href="README_de.md">Deutsch</a> |
  <a href="README_pt.md">Português</a> |
  <a href="README_ru.md">Русский</a> |
  <strong>العربية</strong>
</p>

<p align="center" dir="ltr">
  <a href="../../paper/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b.svg" alt="Paper PDF"></a>
  <a href="https://huggingface.co/FURUILONG/loop-hsb-m-final"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-ffd21e.svg" alt="Hugging Face Weights"></a>
  <a href="https://github.com/furuilon/loop-hsb/actions/workflows/ci.yml"><img src="https://github.com/furuilon/loop-hsb/actions/workflows/ci.yml/badge.svg" alt="CI Tests"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg" alt="PyTorch"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab.svg" alt="Python 3.11+"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</p>

التنفيذ الرسمي بـ PyTorch لورقة **Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models** للمؤلف **Ruilong Fu** (`furuilong2@gmail.com`).

- **الورقة البحثية**: [paper/main.pdf](../../paper/main.pdf) (مصدر LaTeX في [`paper/main.tex`](../../paper/main.tex))
- **أوزان النموذج**: [`FURUILONG/loop-hsb-m-final`](https://huggingface.co/FURUILONG/loop-hsb-m-final) (نموذج `LoopTRM` بـ 4.09M معامل) و [`FURUILONG/loop-hsb-m0-atomic`](https://huggingface.co/FURUILONG/loop-hsb-m0-atomic) (القاعدة الذرية M<sub>0</sub>) — [مجموعة Hugging Face](https://huggingface.co/collections/FURUILONG/loop-hsb-6b1148a9c63501f263a6ab1d)

<p align="center">
  <img src="../../paper/figures/fig1_method_overview.png" alt="نظرة عامة على Loop-HSB" width="96%">
</p>

## نظرة عامة

هل يستطيع محوّل تكراري متشارك الأوزان (4.09M معامل) تم تدريبه مسبقًا على دلالات التعليمة الواحدة فقط (H ≤ 1) توسيع أفق الاستدلال الخوارزمي دون أي مُتحقِّق خارجي أو مفسّر أو نموذج معلّم؟

تعاني طرق التدريب الذاتي الخالية من المتحقق (مثل التصويت بالأغلبية وتقليل الإنتروبيا) من انهيار الأخطاء المترابطة خارج التوزيع. يتجاوز **Loop-HSB** هذا القيد على آلة افتراضية حتمية بأربعة مسجلات فوق Z<sub>16</sub><sup>4</sup> (65,536 حالة) عبر أربعة مكونات:

1. **العزل الثابت Oracle Air-Gap (`src/tiny_vm/airgap.py`)**: تحقق آلي من الشيفرة يضمن عدم استيراد `vm_oracle.py` مطلقًا في `hsb_views.py` أو `bootstrap_loop.py`.
2. **مناظير تماثلية غير متجانسة 2+2 (`src/tiny_vm/hsb_views.py`)**: تقييم البرامج غير الموسومة عبر أربعة مسارات متميزة جبريًا (π<sub>1</sub>, π<sub>2</sub> تقسيمات متخالفة مع فرد مسطح لـ `IFNZ`؛ π<sub>3</sub> تبديل عكسي للمسجلات S<sub>4</sub>؛ π<sub>4</sub> ثنائية جبرية وتبديل التعليمات المستقلة) مع إجماع ≥ 3/4.
3. **إشراف كامن لنقطة المنتصف دون أوراكل (`src/model/loop_trm.py`)**: استخراج الحالات الوسيطة (s<sub>mid</sub>, α ∈ [0.3, 0.7]) مباشرة من حدود التفكيك الفائزة دون حساب إضافي لتدريب Y<sub>t<sub>mid</sub></sub> و {Y<sub>T-1</sub>, Y<sub>T</sub>} عبر نفس رأس الإخراج الانحداري الذاتي من 4 خطوات.
4. **إعادة التجميع المتوازن Reset-to-M<sub>0</sub> (`src/train/bootstrap_loop.py`)**: إعادة تهيئة الأوزان من M<sub>0</sub> في كل جولة مع 18,000 برنامج/جولة (45% جديد / 25% تاريخ / 30% مراسي ذرية) وتوقف مبكر بـ 10% تحقق زائف (< 1.1 GB VRAM).

## النتائج الرئيسية

المتوسط ± الانحراف المعياري عبر 3 بذور (`42, 43, 44`) بميزانية 18,000 برنامج/جولة (`Upper` على البذرة 42؛ H ≥ 4 على هياكل OOD منفصلة):

| الطريقة | H=1 EM (%) | H=2 EM (%) | H=2 pass@64 (%) | H=4 pass@64 (%) | دقة أزواج CF الفعالة (%) ↑ | معدل الانقلاب الخاطئ (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (القاعدة الذرية) | 100.0 ± 0.0 | 6.2 ± 1.8 | 6.7 ± 0.9 | 0.0 ± 0.0 | 1.3 ± 0.6 | 24.5 ± 3.6 |
| B1 (التصويت بالأغلبية) | 96.6 ± 3.6 | 5.7 ± 1.2 | 7.5 ± 1.1 | 0.0 ± 0.0 | 1.3 ± 0.6 | 18.2 ± 4.7 |
| B2 (FlatGPT + HSB) | 97.7 ± 0.1 | 39.6 ± 3.6 | 59.3 ± 6.6 | 4.0 ± 1.9 | 5.2 ± 2.4 | 42.3 ± 5.5 |
| FlatGPT + Mid-Aux | 98.5 ± 0.4 | 52.1 ± 2.4 | 71.7 ± 0.6 | 8.2 ± 1.7 | 9.7 ± 4.1 | 35.3 ± 4.2 |
| Loop-HSB (بدون Mid-Sup) | 96.9 ± 1.6 | 26.2 ± 3.0 | 50.2 ± 6.5 | 3.5 ± 2.2 | 1.5 ± 0.7 | 39.7 ± 6.3 |
| **Loop-HSB (الكامل)** | **98.7 ± 0.8** | **29.2 ± 2.0** | **60.5 ± 5.8** | **5.8 ± 2.1** | **5.3 ± 1.7** | **21.7 ± 4.1** |
| Upper (أوراكل) | 97.5† | 14.5† | 27.0† | 9.0† | 1.5† | 8.0† |

<sub>† تم التقييم على البذرة الأساسية 42؛ تعرض جميع الصفوف الأخرى المتوسط ± الانحراف المعياري عبر البذور 42 و43 و44.</sub>

في التدقيق على H ∈ {2, 4} (B<sub>max</sub> = 1)، يرفع الإجماع التماثلي 2+2 دقة M<sub>0</sub> من 3.75% إلى **99.83%** بنقاء **100.00%** (مقابل 4.31% لـ B1)، مخفضًا تصادم الأخطاء بأكثر من 5,000 ضعف (κ<sub>uncond</sub> = 0.00014 مقابل 0.7782). وعبر الجولات يحافظ على متوسط نقاء **92.7%** مقابل **1.4%** لـ B1.

<p align="center">
  <img src="../../paper/figures/fig4_error_decorrelation.png" alt="فك ارتباط الأخطاء والنقاء" width="90%">
</p>

## التثبيت وإعادة الإنتاج

<div dir="ltr">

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

</div>

## الاستشهاد والترخيص

- **الشيفرة والأوزان**: [رخصة MIT](../../LICENSE).
- **الورقة والرسوم والبيانات**: CC BY 4.0.

<div dir="ltr">

```bibtex
@article{fu2026loophsb,
  title   = {Spatio-Temporal Homomorphic Self-Bootstrapping for Tiny Recurrent Models},
  author  = {Fu, Ruilong},
  year    = {2026},
  url     = {https://github.com/furuilon/loop-hsb}
}
```

</div>
</div>
