# ASR for Accessibility — Pipeline Guide

This repo contains one pipeline for adapting Qwen3-ASR to Parkinson's speech. It starts with the SAP dataset, then prepares the data, trains LoRA adapters, and evaluates them. The original audio is never modified.

## 1. Why we built it this way

Our first finding was that the general-purpose ASR model was already fairly good **on average**. For example, Qwen's zero-shot WER was **8.91% on the independent test set**. But this average hid a large speaker gap. In our training-speaker baseline analysis, the hardest 25% of speakers had a mean WER of **22.62%**, versus **5.35%** for the others.

So simply training on more random recordings was not our main goal. We wanted the model to learn more from speakers it struggled with, without ignoring the rest. We also found that the dataset was dominated by commands. So we balanced speech categories during training, too.

Our approach has three parts:

- **Difficulty-aware sampling:** use each *training* speaker's zero-shot WER to decide how often to sample them.
- **Category balancing:** target **50% Commands, 30% Novel Sentences, 20% Spontaneous Speech** in training draws.
- **Parameter-efficient adaptation:** train small LoRA adapters instead of updating the full Qwen model. We test decoder-only LoRA and audio-encoder-plus-decoder LoRA.

The goal is not just a lower average WER. It is better recognition for speakers who are harder for the original model.

## 2. What each file does

These are the **14 tracked files** in the cleaned repo.

| File | Purpose |
|---|---|
| `README.md` | Project entry point and basic setup. |
| `.gitignore` | Keeps private data, run outputs, model weights, and local environments out of Git. |
| `requirements.txt` | Dependencies for the native Qwen `-hf` baseline. |
| `requirements-finetune.txt` | Dependencies for Qwen ASR + LoRA training and evaluation. Use a separate environment if package versions conflict. |
| `run_asr_baselines_v2.py` | Runs the initial zero-shot ASR comparisons, including Qwen, Whisper, and Cohere. |
| `run_qwen_full_baseline.py` | Runs the Qwen `-hf` baseline by split and produces **training-speaker WER weights**. |
| `fine-tuning-pipeline/README.md` | Longer technical notes; some older experiment descriptions may be outdated. |
| `fine-tuning-pipeline/prepare_dataset.py` | Finds Parkinson's speakers, cleans transcript markup, and makes speaker-disjoint train/val/test manifests. |
| `fine-tuning-pipeline/fine_tune_data_prepare.py` | Converts cleaned manifests to Qwen's training format. It also checks audio paths and filters training categories. |
| `fine-tuning-pipeline/category_probs.json` | Stores the 50/30/20 training category targets. |
| `fine-tuning-pipeline/sampling.py` | Implements E3 Hard Threshold and E4 Continuous difficulty-aware sampling. |
| `fine-tuning-pipeline/qwen_backend.py` | Loads Qwen3-ASR, prepares audio/text batches, and attaches LoRA modules. |
| `fine-tuning-pipeline/train.py` | Runs QLoRA training, saves checkpoints, and supports safe resume. |
| `fine-tuning-pipeline/evaluate.py` | Runs inference, compares WER/CER by speaker and category, and selects the best validation checkpoint. |

The old EDA scripts were removed during repo cleanup. Their dataset findings and baseline results are described below, but this repo does **not** contain a separate EDA runner.

## 3. Our pipeline

**Preprocessing → EDA / baseline → four experiments → checkpoint selection → final test**

**Preprocessing.** We read the original SAP metadata and select Parkinson's Disease speakers. We remove square-bracket annotations, keep the words inside parentheses, and exclude recordings with curly-brace or invalid markup. Then we create speaker-disjoint manifests. In our prepared dataset, we had **221 train, 25 validation, and 35 test speakers**. The original SAP Dev speakers are reserved for test. No WAV file is copied or changed.

**EDA and zero-shot baseline.** We checked the data distribution and measured WER by speaker and speech category. Commands made up about **67%** of the raw PD recordings, while spontaneous prompts were about **11%**. Qwen performed well overall, but some speakers were much harder. We use **training-speaker** baseline WER to create sampling weights. Validation and test WER never determine training weights.

**Four fine-tuning experiments.** All four use the same three-category targets and 4-bit QLoRA. Only the sampling method and LoRA target change.

| Experiment | Sampling | LoRA targets |
|---|---|---|
| **E3_L1** | Hard Threshold | Decoder only |
| **E3_L2** | Hard Threshold | Audio encoder + decoder |
| **E4_L1** | Continuous difficulty | Decoder only |
| **E4_L2** | Continuous difficulty | Audio encoder + decoder |

**E3:** the top 25% hardest *training* speakers get **50% of training draws**; other speakers get the other 50%. Sampling is speaker-first within each category, not dominated by speakers with more clips.

**E4:** every training speaker gets a smooth weight based on their baseline WER. Harder speakers are sampled more often, but there is no binary hard/easy cutoff. We use smoothing and a WER cap so a few extreme speakers do not dominate.

**Evaluation.** We train for 2,000 optimizer steps and select checkpoints using validation WER. The four models were compared on the **same 1,000 validation recordings**. Then we froze E3_L2's selected adapter and evaluated it once on the **full independent test set**.

| Matched validation (1,000 clips) | WER |
|---|---:|
| E3_L1 | 8.27% |
| **E3_L2** | **7.78%** |
| E4_L1 | 8.48% |
| E4_L2 | 8.21% |

**Final model:** E3_L2, checkpoint 1000. On **14,487 test recordings from 35 unseen speakers**, WER decreased from **8.91% to 6.74%** (**24.34% relative reduction**), and **34/35 speakers** improved. The main gain was on Commands. Spontaneous speech improved only slightly, so it remains an important limitation.

## 4. How to reuse the pipeline

Run these commands from the **repo root**. The examples use Windows Git Bash with the correct Python environment activated. Replace the SAP location with your approved local path. Keep all `data/` and `runs/` folders private.

### Step 1 — Prepare the PD splits (CPU)

```bash
python fine-tuning-pipeline/prepare_dataset.py \
  --root "C:/SAP_downsampled_database" \
  --out data/pd_prepared \
  --seed 42 --val-speakers 25
```

This writes `train.jsonl`, `val.jsonl`, `test.jsonl`, `speaker_split.json`, and a cleaning report. Reuse the **same saved split** for all experiments.

### Step 2 — Build training-speaker difficulty scores (GPU)

Use the native Qwen `-hf` baseline environment for this step:

```bash
python run_qwen_full_baseline.py \
  --data-dir data/pd_prepared --splits train \
  --out runs/qwen_full_baseline
```

The file we need next is `runs/qwen_full_baseline/train/training_sampling_weights.csv`. Its `difficulty_wer_percent` column is the training-speaker difficulty signal. The `-hf` baseline and the `qwen-asr` fine-tuned evaluator use different backends, so **do not compare their absolute WER numbers directly**.

### Step 3 — Prepare Qwen training data (CPU)

Switch to the Qwen/LoRA environment. For the final experiments, we used **no audio-duration cutoff**:

```bash
python fine-tuning-pipeline/fine_tune_data_prepare.py \
  --train data/pd_prepared/train.jsonl \
  --val data/pd_prepared/val.jsonl \
  --out data/qwen_finetuning \
  --audio-root "C:/SAP_downsampled_database" \
  --max-duration 0 --verify-audio \
  --train-categories \
    "Digital Assistant Commands" \
    "Novel Sentences" \
    "Spontaneous Speech Prompts"
```

### Step 4 — Train one configuration (GPU)

Example: **E3_L2**, our best validation configuration.

```bash
python fine-tuning-pipeline/train.py \
  --backend qwen \
  --train-manifest data/qwen_finetuning/train.jsonl \
  --val-manifest data/qwen_finetuning/val.jsonl \
  --speaker-wer-csv runs/qwen_full_baseline/train/training_sampling_weights.csv \
  --category-probs fine-tuning-pipeline/category_probs.json \
  --sampling hard_threshold --lora encoder_decoder \
  --lora-r 16 --lora-alpha 32 \
  --load-in-4bit 1 --gradient-checkpointing 1 \
  --batch-size 1 --grad-acc 8 \
  --max-steps 2000 --learning-rate 1e-4 \
  --lr-scheduler-type constant_with_warmup --warmup-steps 60 \
  --save-steps 250 --save-total-limit 20 \
  --output-dir runs/my_e3_l2/train
```

For the other three experiments, change **only** `--sampling` and `--lora` using the four-setting table above. Use a **new output folder** for every run. Full-length recordings can require more GPU memory.

### Step 5 — Select the best checkpoint (GPU)

```bash
python fine-tuning-pipeline/evaluate.py select-best \
  --train-run runs/my_e3_l2/train \
  --manifest data/pd_prepared/val.jsonl \
  --audio-root "C:/SAP_downsampled_database" \
  --out runs/my_e3_l2/checkpoint_selection \
  --max-utts 1000 --max-duration 0 --seed 42 \
  --metric overall_wer
```

This ranks saved checkpoints on the same fixed validation subset and exports `best-adapter/`. It does **not** use the test set for model selection.

### Step 6 — Evaluate a frozen model (GPU, then CPU)

```bash
python fine-tuning-pipeline/evaluate.py infer \
  --manifest data/pd_prepared/test.jsonl --split test --final \
  --audio-root "C:/SAP_downsampled_database" \
  --max-utts 0 --max-duration 0 \
  --out runs/my_e3_l2/test_zero_shot

python fine-tuning-pipeline/evaluate.py infer \
  --manifest data/pd_prepared/test.jsonl --split test --final \
  --audio-root "C:/SAP_downsampled_database" \
  --adapter runs/my_e3_l2/checkpoint_selection/best-adapter \
  --max-utts 0 --max-duration 0 \
  --out runs/my_e3_l2/test_adapted

python fine-tuning-pipeline/evaluate.py compare \
  --baseline runs/my_e3_l2/test_zero_shot \
  --finetuned runs/my_e3_l2/test_adapted \
  --out runs/my_e3_l2/test_comparison
```

`compare` reports overall WER/CER, hard versus other speakers, category breakdowns, and speaker-level changes. **Only run the independent test after the model is frozen.** Do not use its results to tune the model.

## 5. Handoff notes

- `data/` contains restricted transcripts, paths, and speaker IDs. `runs/` contains predictions, checkpoints, and adapters. **Do not commit these folders.**
- Keep the original speaker split and the training difficulty CSV with the private handoff artifacts. They are needed to reproduce the same run.
- The trained **LoRA adapter** is separate from the base Qwen model. To run it elsewhere, load the same compatible Qwen model and the saved adapter.
- We used one fine-tuning seed. Results are promising, but they do not establish statistical significance.
- The biggest remaining issue is **spontaneous and long-form speech**. The final test also showed a small increase in insertion errors after adaptation.
