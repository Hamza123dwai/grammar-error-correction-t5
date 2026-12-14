# English Grammatical Error Correction with T5

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square) ![Gradio](https://img.shields.io/badge/Gradio-F97316?style=flat-square)

> تصحيح الأخطاء النحوية والإملائية في الجمل الإنجليزية باستخدام نموذج T5 مدرَّب على ثلاث مراحل.

A sequence-to-sequence **Grammatical Error Correction (GEC)** system based on `t5-small` (~60M parameters). It was trained in three stages and evaluated on **JFLEG** with the **GLEU** metric. A Gradio app is included.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hamza123dwai/grammar-error-correction-t5/blob/main/notebooks/02_evaluation_and_gradio_app.ipynb)

## Results on JFLEG test (748 sentences)

| Setup | GLEU | Δ vs baseline |
|---|---:|---:|
| Baseline (no correction) | 0.7736 | – |
| **Stage 2: fine-tuned on JFLEG-val (adopted)** | **0.7977** | **+0.0241** |
| Stage 3: + CoEdIT | 0.7873 | +0.0138 |

## Training stages

| Stage | Data | Key settings |
|---|---|---|
| 1. Pre-training | `agentlans/grammar-correction` (C4_200M-derived, 60K pairs) | lr 3e-4 · batch 32 · 3 epochs · max length 64 |
| 2. Domain fine-tuning | `jhu-clsp/jfleg` validation (3,020 pairs after expanding references) | lr 5e-5 (to avoid forgetting) · 5 epochs · max length 128 |
| 3. Extra data | `grammarly/coedit` GEC subset (18.8K pairs) | lr 5e-5 · 3 epochs (not adopted) |

Lessons learned: a max length of 64 truncated long sentences, so it was raised to 128. More data (CoEdIT) did not improve GLEU, so stage 2 was kept.

## Usage

```python
from transformers import T5Tokenizer, T5ForConditionalGeneration
tok = T5Tokenizer.from_pretrained("path/to/t5_small_gec_stage2_final")
model = T5ForConditionalGeneration.from_pretrained("path/to/t5_small_gec_stage2_final")

ids = tok("grammar: She dont like going to school everyday.", return_tensors="pt")
print(tok.decode(model.generate(**ids, num_beams=4, max_length=128)[0], skip_special_tokens=True))
# -> She doesn't like going to school every day.
```

The **Gradio app** has two tabs: correct a single sentence, or upload a `.txt` file and download the corrections as CSV.

## Repository structure

```text
notebooks/
├── 01_t5_gec_training.ipynb            # 3-stage training + evaluation
└── 02_evaluation_and_gradio_app.ipynb  # results summary + interactive demo
```

## How to run

The notebooks were developed on **Google Colab** (GPU runtime recommended).

1. Open a notebook with the Colab badge above, or clone the repo:
   ```bash
   git clone https://github.com/Hamza123dwai/grammar-error-correction-t5.git
   cd grammar-error-correction-t5
   pip install -r requirements.txt
   ```
2. In Colab choose **Runtime → Change runtime type → GPU**.
3. Update the Google Drive paths at the top of each notebook (`/content/drive/MyDrive/...`) to where you keep the data.
4. Run the cells from top to bottom.

> Datasets and trained weights are not stored in this repository because of their size. Each notebook downloads or loads them as described in the **Data** section.
