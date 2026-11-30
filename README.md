# ResCURE
The official repository of Paper *ResCURE: Scaffolding Counselors on Client Resistance with Sequential LLM Reasoning*


This repository includes code and data for reproducing (1) RESCURE train/eval, and (2) the human–AI collaboration primary statistics.

```text
rescure_repro/
├── README.md
├── requirements.txt
├── data/training/          # training JSONL schema + 1 anonymized sample
├── code/                   # SFT train / offline metrics
└── human_ai_study/
    ├── data/               # anonymized scores used by the primary analysis
    └── scripts/            # LMM / ANCOVA / Kruskal–Wallis export
```

## 1. Training data sample

Location: [`data/training/sample.jsonl`](data/training/sample.jsonl)

One example in the **same schema used for SFT training**, taken from human–AI study formal item **Q1（争辩）**:

- `context` + `utterance` → dialogue ending with client resistance utterance
- `major` / `understanding` / `reply` → RESCURE analysis and candidate reply

See [`data/training/README.md`](data/training/README.md).

> Full `train/valid/test.jsonl` splits are not bundled here. Place them under `data/training/` to run training end-to-end.


### Data Availability Statement

Applicants should download the Data Use Agreement from the designated folder and complete it in accordance with the instructions provided. The completed agreement should then be sent by email to the first author of this paper (email: lianqi@westlake.edu.cn), with both supervisors copied (CC). The application must also include photographs of the applicant’s student ID card and national identity card. These photographs may be watermarked with the following statement: “For the sole purpose of applying for data use from the Deep Learning Laboratory, Westlake University.” All required materials should be submitted together to facilitate timely review. Access to the data will be granted only after the request has been approved and the signed Data Use Agreement has been received.



## 2. Train / test code

Location: [`code/`](code/)

| Script | Role |
|---|---|
| `train_qwen35_lora_reply.py` | LoRA SFT |
| `eval_test_metrics.py` | Offline type / understanding / reply metrics on `test_predictions.jsonl` |

### Environment packages (train / test)

Recommended: Python ≥ 3.10, a CUDA GPU, and a matching PyTorch build.

Install the packages listed in [`requirements.txt`](requirements.txt):

```bash
pip install -r requirements.txt
```

Packages required to run `code/train_qwen35_lora_reply.py` and `code/eval_test_metrics.py`:

| Package | Used for |
|---|---|
| `torch` | Model training and generation |
| `transformers` (≥ 4.45) | Tokenizer, base model, `Trainer` |
| `peft` | LoRA adapters |
| `accelerate` | Hugging Face training stack |
| `sacrebleu` | BLEU / chrF in offline test metrics |

Also set the base model path (local checkpoint or Hugging Face id):

```bash
export RESCURE_BASE_MODEL=/path/to/Qwen3.5-9B
```

### Example commands

```bash
# Supervised fine-tuning (needs data/training/{train,valid,test}.jsonl)
python code/train_qwen35_lora_reply.py

# Metrics on written test predictions
python code/eval_test_metrics.py
```

Outputs are written under `outputs/sft`.


## 3. Human–AI collaboration experiment

Location: [`human_ai_study/`](human_ai_study/)

### Data (PII removed)

Only the fields required for the audited primary analysis are kept.
See [`human_ai_study/data/README.md`](human_ai_study/data/README.md).

- `person_level.csv` — 49 participants, baseline / post / Δ
- `item_level.csv` — 392 formal item scores for the LMM
- `participant_demographics.csv` — signup demographics for the same 49 participants (ids match `G*_S**`)

### Statistics code

```bash
pip install numpy pandas scipy statsmodels pingouin
python human_ai_study/scripts/export_human_ai_primary_results.py
```

This recomputes:

- person-level descriptives (G1/G2/G3)
- baseline-adjusted LMM contrasts with Holm correction and common-residual Cohen’s *d*
- ANCOVA adjusted means
- Kruskal–Wallis / Dunn checks on raw Δ (unadjusted pairwise *p*)

Results are written to `human_ai_study/outputs/human_ai_primary_results.json`.

Supporting modules:

- `analyze_poc_baseline_models.py` — `fit_lmm`, `fit_ancova`, `kruskal_wallis_dunn`
