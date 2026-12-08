# Shared PD ASR Fine-Tuning Pipeline

**Project:** CSC2701 — Adaptive Speech Recognition for Accessible Communication  
**Backend currently implemented:** Qwen3-ASR-1.7B (`qwen-asr`)  
**Last verified:** November 29, 2026  
**Environment tested:** Windows + Git Bash, one NVIDIA RTX 4070 (12 GB), Python virtual environment

> **Status:** Fresh end-to-end smoke test **passed** (2 optimizer steps), followed by checkpoint-resume smoke test **passed** (resume from step 2 to total step 4). Both exercised Qwen inference, paired evaluation, and best-checkpoint selection. **A 2,000-step, no-duration-limit run has not yet been verified.** Smoke-test WER is not evidence of model quality.

This README documents the **new shared pipeline**. It does **not** use the older `run_asr_baselines.py`, `train_qwen_lora.py`, or `compare_runs.py` for inference, training, or scoring. Existing **TRAIN-only** zero-shot speaker WER estimates are reused as sampling metadata.

**Quick commands (Git Bash, from repository root):**

```bash
# Start-to-finish integration test
bash smoke_l2_fresh.sh

# Continue that EXACT fresh smoke run from global step 2 to 4
bash smoke_l2_resume.sh "runs/smoke_l2_resume_ready_<ACTUAL_RUN_TAG>"

# Main run: 2,000 steps, no duration filter, logged, best checkpoint selected
bash run_continuous_l2_2000_unlimited_logged.sh

# Later: extend that training run to 4,000 TOTAL steps
RUN_DIR="runs/continuous_l2_2000_unlimited_<ACTUAL_RUN_TAG>/train" TOTAL_STEPS=4000 bash resume_continuous_l2.sh
```

**Run only one experiment at a time on the shared GPU**, and use fresh output directories for non-resume steps. See §8 for explanations and manual commands.

---

## 1. High-level flow

```text
Existing, cleaned, speaker-disjoint PD dataset
  data/pd_prepared/train.jsonl
  data/pd_prepared/val.jsonl
  + original WAV files on local SAP storage
                    |
                    v
      fine_tune_data_prepare.py                    [CPU]
      - repair relocated audio paths
      - optionally filter duration/categories
      - add Qwen ASR training prefix
      - generate full train, validation, pilot JSONLs
                    |
                    +<--- category_probs.json (50 / 30 / 20)
                    +<--- TRAIN zero-shot speaker WER CSV
                    |
                    v
               sampling.py                        [CPU]
      Category -> Speaker -> Recording
      - continuous / hard_threshold
      - weighted sampling WITH replacement
                    |
                    v
                 train.py                         [GPU]
      - Hugging Face Trainer + PEFT LoRA
      - checkpoint save / resume / extension
      - gradient, GPU and config audit
                    |
                    v
              qwen_backend.py                     [GPU]
      - Qwen loading / audio collation
      - decoder-only or encoder+decoder LoRA
                    |
                    v
         checkpoint-* / adapter-final
                    |
                    v
          evaluate.py infer                       [GPU]
      zero-shot Qwen vs selected LoRA adapter
                    |
                    v
          evaluate.py compare                     [CPU]
      matched WER/CER, speaker, hard/other,
      category and duration analysis
                    |
                    v
          evaluate.py select-best                 [GPU + CPU]
      evaluate all retained checkpoints on
      matched validation audio, rank by WER,
      preserve best-adapter/ separately
```

**Key distinction:** The training sampler does **not** produce a fixed resampled JSONL. It produces a probability for every original training row. The Trainer then draws recording indices dynamically with replacement.

## 2. Repository layout and file responsibilities

The scripts below assume they are run from the **repository root** (the directory containing `fine-tuning-pipeline/`, `data/`, and `runs/`).

```text
ASR-for-Accessibility/
├── fine-tuning-pipeline/
│   ├── fine_tune_data_prepare.py       # prepare Qwen-format manifests
│   ├── sampling.py                     # shared category/speaker/recording sampler
│   ├── category_probs.json             # category exposure target
│   ├── qwen_backend.py                 # model-specific loading, collation and LoRA
│   ├── train.py                        # shared Trainer + checkpoint resume
│   ├── evaluate.py                     # independent infer / compare / select-best
│   └── README.md                       # this documentation (copy into folder)
├── smoke_l2_fresh.sh                   # end-to-end smoke from scratch
├── smoke_l2_resume.sh                  # resume previous smoke from 2 -> 4 steps
├── run_continuous_l2_2000_unlimited_logged.sh
│                                       # full run, logging + checkpoint selection
├── resume_continuous_l2.sh             # extend/restart a training run
├── data/pd_prepared/                   # PRIVATE upstream train/val/test JSONLs
└── runs/                               # PRIVATE outputs; must be Git-ignored
```

| File | Responsibility | Important behavior |
|---|---|---|
| `fine_tune_data_prepare.py` | Convert the **already-cleaned** PD train/val manifests to Qwen training manifests. | Resolve `audio_relpath` under `--audio-root`, verify WAV files, optionally filter duration and TRAIN categories, check split isolation, generate `train_pilot.jsonl` and `preparation_report.json`. Does **not** redo transcript cleaning or speaker splitting. |
| `category_probs.json` | Common speech-category exposure policy. | Commands 0.50, Novel Sentences 0.30, Spontaneous Speech Prompts 0.20. Exact names must match manifest categories. |
| `sampling.py` | Provide `load_speaker_wer_csv`, `calculate_probabilities`, `build_sampler`. | Both difficulty strategies use **Category → Speaker → Recording**; reads TRAIN zero-shot speaker WER only; returns a PyTorch `WeightedRandomSampler`. |
| `qwen_backend.py` | Own Qwen-specific model and data processing. | Qwen3-ASR load, optional 4-bit NF4, audio resampling to 16 kHz mono, prompt/target label masking, PEFT target selection and first-backward gradient audit. |
| `train.py` | Run the shared training loop and save state. | Checks speaker separation, hashes the manifests/config/source, builds sampler, trains LoRA, saves `checkpoint-*`, `adapter-final`, logs and GPU stats. Supports guarded resume. |
| `evaluate.py` | Independent held-out evaluation. | `infer` for zero-shot/adapter inference, `compare` for strict CPU-only paired metrics, `select-best` for checkpoint ranking and independent best-adapter preservation. |
| `smoke_l2_fresh.sh` | Check the whole pipeline from zero. | Fresh data preparation, 8k pilot, 2-step Continuous + L2 LoRA, matched 20-utterance validation, evaluate checkpoint-1 and checkpoint-2. |
| `smoke_l2_resume.sh` | Verify real optimizer-state continuation. | Reuse the **same** run, continue global step 2 → 4, reevaluate and rank all four checkpoints. |
| `run_continuous_l2_2000_unlimited_logged.sh` | Main end-to-end experiment runner. | Full eligible TRAIN pool, 2,000 optimizer steps, no duration cutoff, paired validation, optional best-checkpoint selection, automatic `terminal.log`. |
| `resume_continuous_l2.sh` | Continue a run without retraining earlier steps. | Reconstructs immutable CLI arguments from `training_config.json`, sets a larger **total** step target, calls `train.py --resume-from latest`. Training only: rerun evaluation separately. |

**Only Qwen is registered as a backend today.** `train.py` is structured for future ASR backends, but those are not implemented/tested here.

## 3. Inputs and data contracts

### 3.1 Upstream manifests (private)

`data/pd_prepared/train.jsonl` and `val.jsonl` were generated previously by the PD preprocessing pipeline. They contain cleaned transcription text and fields including:

```text
audio_path, audio_relpath, text, speaker_id, category, split (if present)
```

The original WAV paths may refer to an older SAP storage location. Pass `--audio-root` to resolve them using `audio_relpath` **without modifying source audio or upstream manifests**.

Previously reported **post-cleaning** PD split counts (before optional duration/category filtering):

| Split | Speakers | Recordings |
|---|---:|---:|
| Train | 221 | 91,035 |
| Validation | 25 | 10,733 |
| Test | 35 | 14,487 |

Speaker overlap is zero. Test speakers remain untouched until final evaluation.

### 3.2 Prepared training manifests

`fine_tune_data_prepare.py` writes to a **new private** directory:

```text
prepared/
├── train.jsonl
├── val.jsonl
├── train_pilot.jsonl
└── preparation_report.json
```

A prepared row contains `audio`, `text`, `speaker_id`, `category`; its `text` starts with `language English<asr_text>`. The prefix is a **training instruction**, not part of the reference transcript.

- The 30-second smoke configuration retained **87,875 training recordings / 221 speakers** and **10,260 validation recordings / 25 speakers**, with an 8,000-recording pilot.
- The no-duration-limit configuration (`--max-duration 0`) prepares a *different* data pool; obtain its exact counts from the new `preparation_report.json` rather than copying the 30-second numbers.
- `--train-categories` filters TRAIN categories only; validation is **not category-balanced or category-filtered** by this option.
- The pilot is a deterministic subset that retains at least one recording per speaker when its requested size permits. The pilot itself is not the final sampling distribution.

### 3.3 Speaker difficulty CSV

Existing private input:

```text
runs/qwen_full_baseline/train/training_sampling_weights.csv
```

Required columns: `speaker_id`, `difficulty_wer_percent`. The loader converts `15.0` to a WER fraction `0.15`. The score is **zero-shot TRAIN speaker WER**, used solely for training sampling. Never use validation or test WER to determine training weights.

**Backend comparability:** This difficulty CSV originated from the earlier Qwen `-hf` TRAIN zero-shot analysis. It is an input difficulty proxy, **not** the same as the matched `qwen-asr` zero-shot baseline computed by `evaluate.py` on validation. For fair post-training WER comparison, use `evaluate.py infer` for both base and adapted models with the **same inference backend/settings**.

## 4. Sampling logic (`sampling.py`)

Every strategy follows the same three-stage *conceptual* process:

1. Choose a **category** `c` with probability `q_c` from `category_probs.json`.
2. Choose an eligible **speaker** in that category according to the selected difficulty strategy.
3. Choose a **recording uniformly** from that speaker/category pair.

The code translates this hierarchy into a probability per recording, preserving the original JSONL row order. Sampling uses `WeightedRandomSampler(replacement=True)`, so a recording can appear more than once and some recordings may not be visited during a finite training run.

### 4.1 Continuous difficulty sampling (E4)

For training speaker `s`:

```text
w_s = (epsilon + min(WER_s, max_wer)) ^ alpha

Default: alpha = 1.0, epsilon = 0.02, max_wer = 0.30
```

For recording `i`, spoken by `s` in category `c`:

```text
P(recording i) = q_c
               * w_s / sum(w_t for eligible speakers t in category c)
               * 1 / (number of eligible recordings for speaker s in category c)
```

**Why speaker-first matters:** Two speakers with equal WER get equal speaker probability *within a category*, regardless of whether one has 10 recordings and the other has 100. `alpha=0` makes speakers uniform within each category; it does **not** remove the category 50/30/20 policy.

### 4.2 Hard-threshold sampling (E3)

- Rank **all eligible training speakers** by TRAIN zero-shot WER.
- Define the hard group as the top `ceil(0.25 * number_of_speakers)`; for 221 speakers this is **56 hard / 165 other**.
- **Within every category**, give 50% speaker-selection mass to the hard group and 50% to the other group; choose uniformly among eligible speakers in the selected group.
- Finally choose one of the chosen speaker/category recordings uniformly.

The resulting probability distribution satisfies **both** overall category 50/30/20 and hard/other 50/50, assuming every configured category has hard and other speakers. The function raises an error if a required category/group cell is empty rather than silently breaking the constraints.

**Interpretation:** This new E3 implementation is explicitly category-aware and speaker-first. Do not assume its sampling distribution is numerically identical to the teammate's *older*, separately implemented experiment grid.

### 4.3 Shared category proportions

`category_probs.json` is currently:

```json
{
  "Digital Assistant Commands": 0.50,
  "Novel Sentences": 0.30,
  "Spontaneous Speech Prompts": 0.20
}
```

Other training categories must be explicitly removed during preparation or added to an agreed category policy; `sampling.py` refuses mismatched categories. The 50/30/20 values describe **expected sampling probability**, not a guarantee of the exact counts in a random batch or epoch.

## 5. Qwen model adaptation and training

### 5.1 LoRA configurations (`qwen_backend.py`)

| LoRA mode | Trainable adapter targets | Base parameters |
|---|---|---|
| `--lora decoder_only` (L1) | Qwen text-decoder self-attention projections | Frozen, including the audio encoder |
| `--lora encoder_decoder` (L2) | Text decoder **and** audio encoder attention projections | Frozen |

Both use LoRA defaults `r=16`, `lora_alpha=32`, `dropout=0.05`. Training defaults to **4-bit NF4 model loading**, gradient checkpointing, and a single CUDA GPU. In the verified Qwen L2 smoke, target discovery found **112 decoder + 96 audio modules**, and both groups had nonzero gradients. These module counts are tied to the current Qwen architecture/version.

The collator loads audio as 16 kHz mono and constructs Qwen ASR task inputs. It masks the prompt and padding labels with `-100` so the training loss targets transcription tokens rather than the entire prompt.

### 5.2 Training process (`train.py`)

1. Validate the private prepared training JSONL and optional speaker-disjoint validation manifest.
2. Load TRAIN-only speaker difficulty and the shared category policy.
3. Build the `WeightedRandomSampler`, indexed against the **same original manifest row order** as the dataset.
4. Load Qwen and apply the chosen LoRA module targets.
5. Train with Hugging Face `Trainer`; audit the first backward gradients.
6. Periodically save **complete** `checkpoint-*` state (model adapter, optimizer, LR scheduler, RNG, trainer state).
7. Save a final inference adapter, training metadata and GPU memory/log summaries.

**Optimizer step vs. recording:** With batch size 1 and gradient accumulation 8, one optimizer update processes eight drawn recordings. Thus 2,000 optimizer steps correspond to approximately **16,000 draws with replacement**, not 2,000 distinct recordings or a full pass over the dataset.

### 5.3 Checkpoint resume and extension

`train.py` supports `--resume-from latest` or an explicit `checkpoint-N` directory **in the original training run**. Resume restores model adapters, optimizer, scheduler and Trainer state; the sampler is re-seeded deterministically by epoch to replay the expected draw sequence. The actual step-2 → step-4 GPU resume was verified on November 29.

Before resuming, the code checks source-code hashes, dependency versions, input hashes, category policy, key hyperparameters and the checkpoint contents. Do not change the training manifest, WER CSV, sampler, code versions, optimizer, batch size, LoRA settings, seed or model while resuming the same experiment.

- `--max-steps 4000` means **4,000 total optimizer steps**, not 4,000 additional steps.
- Extending beyond the original target is supported for `constant` / `constant_with_warmup` learning-rate schedules, not completed `linear` schedules.
- For a fixed warmup schedule, keep the **same** `--warmup-steps` when resuming.
- `adapter-final/` and `best-adapter/` are **inference adapters**, not full training checkpoints. Use `checkpoint-N/` for optimizer-state resume.
- Current resume support is designed for **one GPU, one process**, with `--num-workers 0`. No distributed resume is supported.

## 6. Evaluation logic (`evaluate.py`)

The evaluator is independent of the team's older baseline scripts and supports three subcommands:

| Subcommand | CPU/GPU | What it does |
|---|---|---|
| `infer` | GPU | Loads Qwen3-ASR zero-shot or Qwen + PEFT adapter, transcribes the selected original PD validation recordings, normalizes predictions/references and saves results. |
| `compare` | CPU | Compares precomputed scored predictions on the **same recording IDs**, refuses incomplete/unmatched coverage by default and reports aggregate and subgroup metrics. |
| `select-best` | GPU + CPU | Finds saved `checkpoint-*` adapters, evaluates each on the **same validation subset**, ranks by a predeclared metric and copies the selected adapter to `best-adapter/`. |

### 6.1 Fair metrics and matched coverage

For both reference and hypothesis, `EnglishTextNormalizer` is applied before scoring. Then:

```text
WER (%) = 100 * (Substitutions + Deletions + Insertions) / reference_word_count
CER (%) = 100 * corpus_character_error_rate
```

These are **corpus-level** JiWER calculations, not the average of per-utterance WERs. `compare` additionally reports per-speaker WER, mean speaker WER, hard-vs-other WER (hard = top 25% of *matched validation speakers* by **zero-shot** WER), category WER, and duration buckets where metadata is available.

Keep the model family, `qwen-asr` backend, original validation manifest, seed, `--max-utts`, `--max-duration`, `--max-new-tokens` and quantization setting identical across paired runs. By default, incomplete or mismatched sets are rejected. Overrides (`--allow-partial`, `--allow-config-mismatch`) should be used only for explicitly documented diagnostic analyses, not silent performance comparisons.

**Important:** Always pass the **original** `data/pd_prepared/val.jsonl` to `evaluate.py`, not the `prepared/val.jsonl` whose transcripts have a Qwen training prefix.

### 6.2 Best checkpoint selection

- Default criterion: **lowest overall Validation WER**.
- Alternative predeclared criteria: `hard_wer` or `mean_speaker_wer`.
- Tie-break: lower CER, then earlier step.
- Selection happens **after training**, not as in-training early stopping.
- Only **retained** `checkpoint-*` directories can be ranked. Use sufficient `--save-total-limit` (20 in the 2,000-step script).
- The winner is copied to `checkpoint_selection/best-adapter/` by default so that later checkpoint pruning does not delete the chosen inference adapter.
- `best-adapter/` still needs the pretrained Qwen base model for inference; it is **not** a merged standalone model.

**Selection subset:** The full script uses **200 seeded, matched validation recordings by default**, not the full validation split. Treat this as *preliminary checkpoint selection*; stronger scientific claims require a sufficiently representative validation evaluation and ideally multiple random seeds. `EVAL_UTTS=0` requests all eligible validation recordings and is much more expensive.

## 7. Prerequisites (Git Bash on the approved Windows GPU machine)

From the repository root:

```bash
# Activate the known working environment before launching anything.
source .venv/Scripts/activate
python -c "import torch, peft, qwen_asr, bitsandbytes, jiwer; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"

# Required private inputs
ls data/pd_prepared/train.jsonl data/pd_prepared/val.jsonl
ls runs/qwen_full_baseline/train/training_sampling_weights.csv
ls fine-tuning-pipeline/{train,sampling,qwen_backend,fine_tune_data_prepare,evaluate}.py

# The approved SAP audio root, if different from the defaults below:
# export AUDIO_ROOT="C:/SAP_downsampled_database"
```

Relevant packages include `torch` with CUDA, `transformers`, `accelerate`, `peft`, `bitsandbytes`, `qwen-asr`, `librosa`, `soundfile`, `jiwer`, and `whisper-normalizer`. **Use the already smoke-tested environment** rather than indiscriminately upgrading packages before a resume; dependency versions are checked by the resume contract. The `boson-multimodal` package may have a separate Transformers version conflict and is not required for this Qwen pipeline.

## 8. Commands — quick start and full runs

### 8.1 Fresh end-to-end smoke test (already verified)

```bash
bash smoke_l2_fresh.sh
```

This prepares 30-second-capped data, verifies Continuous speaker-first sampling, trains L2 for **two optimizer steps on the 8,000-recording pilot**, compares 20 matched validation recordings, and selects the best of checkpoints 1 and 2. Copy the **exact private run path** printed at the end.

### 8.2 Checkpoint resume smoke test (already verified)

```bash
bash smoke_l2_resume.sh "runs/smoke_l2_resume_ready_<ACTUAL_RUN_TAG>"
```

This does **not** prepare data again or retrain the first two optimizer steps. It restores `checkpoint-2`, continues to total step 4, reevaluates the model, and reranks checkpoints 1–4 on the same 20 validation recordings.

**Verified observed outcome (integration only):** resumed to global step 4, full checkpoint state available, four checkpoint inference evaluations succeeded and `checkpoint-3` ranked first on the 20-utterance subset. This is not a model-performance result.

### 8.3 Main 2,000-step, unlimited-duration run with log capture

```bash
bash run_continuous_l2_2000_unlimited_logged.sh
```

Or customize the evaluation sample count and audio root:

```bash
AUDIO_ROOT="C:/SAP_downsampled_database" EVAL_UTTS=200 \
  bash run_continuous_l2_2000_unlimited_logged.sh

# Full eligible validation (heavy):
EVAL_UTTS=0 bash run_continuous_l2_2000_unlimited_logged.sh

# Optional: skip checkpoint ranking at end (training + paired evaluation still run):
SELECT_BEST=0 bash run_continuous_l2_2000_unlimited_logged.sh
```

This is **full TRAIN pool**, not the pilot. It uses `--max-duration 0` for both preparation and inference, Continuous α=1, Category 50/30/20, L2 LoRA r=16/alpha=32, batch size 1, gradient accumulation 8, 2,000 steps, 1e-4 LR, fixed 60-step warmup and `constant_with_warmup` schedule. Checkpoints are saved every 250 steps, with retention limit 20. By default 200 validation recordings are used for both paired comparison and checkpoint selection.

The script generates a **new** run folder and automatically saves the entire stdout **and** stderr to:

```text
runs/continuous_l2_2000_unlimited_<RUN_TAG>/terminal.log
```

In another terminal, follow its output (replace the actual run folder):

```bash
tail -f "runs/continuous_l2_2000_unlimited_<RUN_TAG>/terminal.log"
```

The shell redirects through `tee`; do not add another `| tee` unless you deliberately want a second copy. `terminal.log` can contain restricted local paths; keep it private.

### 8.4 Resume the 2,000-step run to a larger **total** step count

```bash
RUN_DIR="runs/continuous_l2_2000_unlimited_<ACTUAL_RUN_TAG>/train" \
TOTAL_STEPS=4000 \
bash resume_continuous_l2.sh
```

To save a separate resume terminal log as well:

```bash
set -o pipefail
RUN_DIR="runs/continuous_l2_2000_unlimited_<ACTUAL_RUN_TAG>/train" \
TOTAL_STEPS=4000 \
bash resume_continuous_l2.sh 2>&1 | tee -a \
  "runs/continuous_l2_2000_unlimited_<ACTUAL_RUN_TAG>/resume_4000.log"
```

The resume helper reads `training_config.json`, selects the newest `checkpoint-*` directory and verifies it before restoring and **continues training only**. It does **not** automatically rerun evaluation, recompute comparison reports or reselect the best checkpoint. Use new output directories when doing those tasks after continuation.

### 8.5 Direct evaluation commands (without the orchestration script)

Set the paths to your actual training run and choose a fresh evaluation output location:

```bash
RUN_ROOT="runs/continuous_l2_2000_unlimited_<ACTUAL_RUN_TAG>"
AUDIO_ROOT="C:/SAP_downsampled_database"
VAL_MANIFEST="data/pd_prepared/val.jsonl"

# Zero-shot Qwen with the same qwen-asr inference settings
python fine-tuning-pipeline/evaluate.py infer \
  --manifest "$VAL_MANIFEST" --audio-root "$AUDIO_ROOT" \
  --out "$RUN_ROOT/manual_zero_shot" \
  --max-utts 200 --max-duration 0 --max-new-tokens 512 \
  --load-in-4bit 1 --seed 42

# Fine-tuned adapter from the current final training step
python fine-tuning-pipeline/evaluate.py infer \
  --manifest "$VAL_MANIFEST" --audio-root "$AUDIO_ROOT" \
  --adapter "$RUN_ROOT/train/adapter-final" \
  --out "$RUN_ROOT/manual_lora" \
  --max-utts 200 --max-duration 0 --max-new-tokens 512 \
  --load-in-4bit 1 --seed 42

# No-GPU paired comparison; exact same successfully scored recordings required
python fine-tuning-pipeline/evaluate.py compare \
  --baseline "$RUN_ROOT/manual_zero_shot" \
  --finetuned "$RUN_ROOT/manual_lora" \
  --out "$RUN_ROOT/manual_comparison"
```

To rank retained checkpoints by validation WER:

```bash
python fine-tuning-pipeline/evaluate.py select-best \
  --train-run "$RUN_ROOT/train" \
  --manifest "$VAL_MANIFEST" --audio-root "$AUDIO_ROOT" \
  --baseline "$RUN_ROOT/manual_zero_shot" \
  --out "$RUN_ROOT/manual_checkpoint_selection" \
  --max-utts 200 --max-duration 0 --max-new-tokens 512 \
  --load-in-4bit 1 --seed 42 --metric overall_wer
```

All `--out` paths must be **new/empty**. To evaluate the independently preserved best model rather than the last-step adapter, replace `--adapter "$RUN_ROOT/train/adapter-final"` with `--adapter "$RUN_ROOT/checkpoint_selection/best-adapter"` and use a different new output directory.

### 8.6 Switch training strategies for controlled experiments

The main orchestration Bash script is currently fixed to **Continuous + L2**. For another arm, use `train.py` directly (or make a copy of the orchestration script and change only the selected experimental factor). Core switches:

| Experimental arm | Train arguments |
|---|---|
| E3 / L1 | `--sampling hard_threshold --lora decoder_only` |
| E3 / L2 | `--sampling hard_threshold --lora encoder_decoder` |
| E4 / L1 | `--sampling continuous --lora decoder_only` |
| E4 / L2 | `--sampling continuous --lora encoder_decoder` |

A minimal **example** using the *already-prepared full training JSONL* (fresh run directory required):

```bash
PREPARED="runs/<EXISTING_PREPARED_RUN>/prepared"
TRAIN_OUT="runs/<NEW_E3_L2_TRAIN_RUN>"
python fine-tuning-pipeline/train.py \
  --train-manifest "$PREPARED/train.jsonl" \
  --val-manifest "$PREPARED/val.jsonl" \
  --speaker-wer-csv runs/qwen_full_baseline/train/training_sampling_weights.csv \
  --category-probs fine-tuning-pipeline/category_probs.json \
  --sampling hard_threshold --lora encoder_decoder \
  --load-in-4bit 1 --gradient-checkpointing 1 \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --batch-size 1 --grad-acc 8 --learning-rate 1e-4 \
  --lr-scheduler-type constant_with_warmup --warmup-steps 60 \
  --max-steps 2000 --save-steps 250 --save-total-limit 20 \
  --log-steps 10 --seed 42 --output-dir "$TRAIN_OUT"
```

For a **fair four-arm comparison**, freeze data and duration policy, model/backend, training budget, category policy, evaluation subset, quantization, seed, optimizer, LoRA rank and LR schedule. Change only `--sampling` and/or `--lora` as the planned experimental factors. Hard threshold and continuous use the **same** prepared training pool and Category 50/30/20 quotas.

## 9. Output artifacts and what to inspect

Main script outputs (folder name includes a unique run tag):

```text
runs/continuous_l2_2000_unlimited_<RUN_TAG>/
├── terminal.log                      # BOTH stdout/stderr from the full Bash pipeline
├── prepared/
│   ├── train.jsonl                   # private, Qwen-prefixed training targets
│   ├── val.jsonl                     # private, Qwen-prefixed validation targets
│   ├── train_pilot.jsonl             # private pilot subset (NOT used by full train)
│   └── preparation_report.json      # retained/excluded counts
├── train/
│   ├── training_config.json          # parameters, hashes, package versions, local paths
│   ├── gradient_check.json           # first-backward LoRA gradient coverage
│   ├── log_history.json              # Trainer training loss / LR history
│   ├── gpu_usage.json                # PyTorch allocated/reserved peak GB
│   ├── checkpoint-250/ ...           # complete HF state for resume
│   ├── checkpoint-2000/
│   ├── adapter-final/                # inference adapter from final training step
│   └── resume_history.jsonl          # only if the run is resumed
├── eval_zero_shot/
│   ├── scored_predictions.jsonl      # private transcript/reference/prediction data
│   ├── summary.json
│   └── run_config.json
├── eval_lora/                         # same file types for final adapter
├── comparison/
│   ├── comparison_report.md          # readable paired WER/CER report
│   ├── comparison_summary.json
│   ├── overall.csv
│   ├── per_speaker.csv               # contains private speaker IDs
│   ├── hard_other.csv
│   ├── per_category.csv
│   └── per_duration.csv
└── checkpoint_selection/             # only when SELECT_BEST=1
    ├── checkpoint_rankings.csv
    ├── selection_report.md
    ├── best_checkpoint.json
    ├── best_adapter_path.txt
    ├── completed_checkpoint_metrics.json
    ├── evaluations/checkpoint-*/
    ├── comparisons/checkpoint-*/
    └── best-adapter/                 # persistent PEFT adapter of winning checkpoint
```

**Where to look first:** `terminal.log` for failures; `train/gradient_check.json` for adaptation coverage; `train/log_history.json` for training loss; `comparison/comparison_report.md` for paired validation results; `checkpoint_selection/checkpoint_rankings.csv` for checkpoint selection. None of these files alone proves statistical significance or generalization.

## 10. Known limitations and safeguards

1. **Long recordings / memory:** `--max-duration 0` removes a **filter**, not a GPU/ASR length limit. With 12 GB VRAM a long example can still cause CUDA OOM. A failed run may need a shorter duration policy or model/optimizer changes before resumption. The pipeline does not silently skip problematic training audio.
2. **Generation length:** `--max-new-tokens 512` still caps the decoded output, even when audio duration is unlimited. Very long transcripts may be truncated; examine length-dependent errors before drawing conclusions.
3. **Checkpoint retention:** At 2,000 steps with saves every 250, there are up to eight regular checkpoints. `save_total_limit=20` retains them for selection; future extensions can exceed that limit and prune older checkpoints. Selection only sees *currently present* checkpoints.
4. **Selection is not final test performance:** The default checkpoint ranking uses 200 validation clips. Do not select hyperparameters on TEST; reserve the original PD TEST split for the agreed final evaluation.
5. **Best vs final adapter:** `train/adapter-final` is the **last-step** adapter. `checkpoint_selection/best-adapter` may come from an earlier step. Inference requires a compatible Qwen base model for either.
6. **Resume requires unchanged inputs/code:** Resume checks hashes, saved package versions and experiment settings. Do not modify the training data or source code mid-run. If a checkpoint is corrupted or incomplete, automatic `latest` may deliberately refuse it; review the run rather than overwriting the folder.
7. **No claim of guaranteed reproducibility across hardware:** Sampler replay is designed for the current single-process setup; changes to package versions or hardware may alter floating-point behavior. No distributed resume support.
8. **Training loss sanity:** Very low loss values were observed in tiny smoke runs; inspect effective target label masking before interpreting a larger training experiment. Smoke-test WER on 20 utterances is not meaningful evidence of improvement.
9. **Source and output privacy:** SAP audio, transcripts, speaker IDs, raw predictions, prepared manifests, WER CSV, adapters, optimizer states, local absolute paths and terminal logs must stay on approved private storage. Ensure `data/` and `runs/` are Git-ignored; review staged changes before pushing source files.
10. **Old experiments are not directly identical:** Teammates' earlier E3/E4 grid and earlier `Qwen/...-hf` zero-shot baseline may use a different sampler implementation, backend, duration policy or subset. Compare only when all required settings are matched and clearly documented.

## 11. Team handoff checklist

- [ ] `python` resolves to the previously smoke-tested CUDA environment.
- [ ] `data/pd_prepared/train.jsonl`, `val.jsonl`, WAV root and TRAIN-only WER CSV exist locally.
- [ ] `fine-tuning-pipeline/` contains **latest** `sampling.py`, resume-enabled `train.py` and `evaluate.py` with `select-best`.
- [ ] `category_probs.json` matches the three training categories exactly.
- [ ] `bash smoke_l2_fresh.sh` completes, saving `checkpoint-1` and `checkpoint-2`.
- [ ] `bash smoke_l2_resume.sh "<actual smoke run>"` continues from step 2 to step 4 and ranks all four checkpoints.
- [ ] For real experiments, freeze duration policy, train steps, evaluation set, seed and selection criterion **before** launching.
- [ ] Check available disk for 8+ full checkpoint states and monitor CUDA memory for long recordings.
- [ ] After training, inspect the paired evaluation report **and** ranked checkpoints, not only `adapter-final`.
- [ ] Keep sensitive results private; commit/push source and nonsensitive documentation only.

### Useful inspections

```bash
python -m py_compile fine-tuning-pipeline/{fine_tune_data_prepare,sampling,qwen_backend,train,evaluate}.py
python fine-tuning-pipeline/train.py --help
python fine-tuning-pipeline/evaluate.py --help
python fine-tuning-pipeline/evaluate.py select-best --help

git status --short
git check-ignore runs/some-private-run/terminal.log
```

---

**Current verified milestone:** Fresh **2-step** and resumed **4-step** end-to-end integration tests passed on November 29, 2026. The **2,000-step unlimited-duration** experiment is the next run and should be reported as pending until its actual training and evaluation artifacts are reviewed.
