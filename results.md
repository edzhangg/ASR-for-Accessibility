# CSC2701 / Care2.0 — Structured Experimental Results (Final)

**Project:** Adaptive Speech Recognition for Accessible Communication (Parkinson's disease speech)  
**Report updated:** December 8, 2026  
**Status:** Four configuration comparisons completed on a matched validation subset; **final independent test completed** for the frozen validation-selected E3_L2 model.  
**Evidence:** Experiment summaries from the project workstation, the previously prepared development-results report, and `FINAL_AGGREGATE_RESULTS.json` (December 8, 2026). This report contains aggregate statistics only, without raw audio, transcripts or speaker identifiers.

## 1. Executive result

**Final held-out test:** The frozen **E3_L2 (hard-threshold speaker sampling + encoder/decoder LoRA), checkpoint 1,000** improved Qwen3-ASR-1.7B from **8.91% to 6.74% WER** and from **5.05% to 4.10% CER**, across **14,487 independent test recordings from 35 held-out speakers**. This is a **2.17 percentage-point / 24.34% relative** WER reduction. **34/35** test speakers improved versus the paired zero-shot system, including **8/9** in the pre-defined hard group.

This is evidence of generalization to the *held-out test speakers* for the selected model, **not** a four-way test-set comparison: only E3_L2, not the other three adapters, was evaluated on this final test set.

## 2. Experimental setup and selection policy

| Variable | Setting | Description |
|---|---|---|
| Base ASR | Qwen3-ASR-1.7B (`qwen-asr` backend) | Both zero-shot and fine-tuned inference use matching backend and decoding settings |
| E3 sampling | Hard threshold | Training speakers ranked by train zero-shot WER; top 25% are hard; 50/50 hard/other sampling within each category |
| E4 sampling | Continuous | Category → speaker → recording weighting, `w_s = (0.02 + min(WER_s, 0.30))^1` |
| L1 adaptation | Decoder-only QLoRA | Adapter weights target the language decoder |
| L2 adaptation | Audio encoder + decoder QLoRA | Adapter weights target both modules |
| Training | 2,000 optimizer steps per run | Category sampling 50% commands / 30% novel / 20% spontaneous; no duration cap |
| Checkpoints | Every 250 steps | Eight checkpoints per run; final step not assumed best |
| Development selection | Minimum validation overall WER | Best checkpoints selected *before* independent test |
| Matched development evaluation | 1,000 recordings, 25 speakers | Same exact recordings / backend / settings for all four adapters |
| Final independent test | 14,487 recordings, 35 speakers | Frozen E3_L2 step-1000 vs matched zero-shot, no new selection or tuning |

**Definition of “hard speaker”:** top 25% by zero-shot per-speaker WER **within the respective split** (7/25 for the matched validation subset; 9/35 for independent test). This is *model recognition difficulty*, **not** a clinical Parkinson's severity label. All three partitions were checked to be speaker-disjoint. The 1,000-recording subset and full validation / test sets are different evaluation populations, so their raw WER values are not directly rank-comparable.

## 3. Four-way matched validation comparison (development result)

All rows below use the same **1,000 validation recordings / 25 speakers** and zero-shot WER **11.64%**. These are development metrics, not final independent test metrics.

| Rank | Configuration | Best step | WER ↓ | CER ↓ | Hard-group WER ↓ | Speakers improved vs zero-shot |
|---:|---|---:|---:|---:|---:|---:|
| **1** | **E3_L2 — hard threshold, encoder + decoder** | **1,000** | **7.78%** | **4.98%** | **21.64%** | 23/25 |
| 2 | E4_L2 — continuous, encoder + decoder | 1,750 | 8.21% | 5.13% | 22.19% | **24/25** |
| 3 | E3_L1 — hard threshold, decoder only | 1,250 | 8.27% | 5.21% | 22.84% | 23/25 |
| 4 | E4_L1 — continuous, decoder only | 1,000 | 8.48% | 5.20% | 23.24% | 23/25 |
| — | Zero-shot (matched baseline) | — | 11.64% | Not reported | 29.93% | — |

**Controlled contrasts on the matched subset:** L2 reduced WER relative to L1 by **0.49 pp** for E3 and **0.27 pp** for E4. E3 reduced WER relative to E4 by **0.21 pp** for L1 and **0.43 pp** for L2. These differences are descriptive, without multi-seed uncertainty or significance estimates. E3 checkpoints were selected using this same 1,000-recording subset; E4 checkpoints were selected on full validation, so the selection protocols are not identical.

**Speaker-level direct comparisons:** E3_L2 outperformed E4_L2 on 14/25 speakers, E4_L2 on 8/25, and 3 tied (hard subgroup: 5/7 vs 2/7). E3_L2 outperformed E3_L1 on 16/25, E3_L1 on 7/25, with 2 tied (hard subgroup: E3_L2 3/7 vs E3_L1 4/7). Aggregate hard-group WER and per-speaker win counts describe different outcomes and must not be conflated.

### Full validation for E4 only — separate dataset

| Adapter | Best step | Zero-shot WER | Adapted WER | Adapted CER | Hard WER | Other WER | Improved speakers |
|---|---:|---:|---:|---:|---:|---:|---:|
| E4_L1 | 1,000 | 13.76% | 9.72% | 6.25% | 25.93% | 3.65% | 25/25 |
| E4_L2 | 1,750 | 13.76% | **9.16%** | **5.91%** | **24.21%** | **3.52%** | 25/25 |

These E4 results use **10,733 validation recordings**, so do **not** directly compare 9.16% with E3_L2's 7.78% on 1,000. The original Qwen `-hf` / Whisper / Cohere zero-shot benchmark used a *separate Qwen backend* and likewise cannot be used as the matched adaptation baseline: Qwen3-ASR-1.7B-hf **10.84% WER / 6.57% CER**; Cohere Transcribe **12.84% / 8.35%**; Whisper-small **35.53% / 28.91%** (all on 10,733 recordings).

## 4. Final independent test accuracy — frozen E3_L2

| Metric | Zero-shot | E3_L2 (checkpoint 1,000) | Change |
|---|---:|---:|---|
| Test recordings / speakers | 14,487 / 35 | 14,487 / 35 | Exactly matched |
| WER | **8.91%** | **6.74%** | **−2.17 pp; −24.34% relative** |
| CER | 5.05% | **4.10%** | −0.95 pp |
| Mean per-speaker WER (unweighted) | 9.75% | **7.08%** | −2.66 pp |
| Speakers with lower WER vs zero-shot | — | **34/35** | 1/35 worsened |
| Hard speakers improved | — | **8/9** | 1/9 not improved |
| Reference words | 183,259 | 183,259 | Identical denominator |

The test baseline (**8.91%**) differs from both development baselines (**11.64%** matched subset, **13.76%** E4 full validation). This indicates split-dependent difficulty; it does not invalidate the paired *within-test* improvement.

## 5. Hard-speaker and category-level generalization

### Hard vs other test speakers

| Group | Speakers | Recordings | Zero-shot WER | E3_L2 WER | Absolute reduction | Relative reduction |
|---|---:|---:|---:|---:|---:|---:|

| Hard | 9 | 3,639 | 20.14% | **15.80%** | 4.33 pp | 21.52% |

| Other | 26 | 10,848 | 5.59% | **4.06%** | 1.53 pp | 27.35% |


Both hard and other speaker groups improved in aggregate. The hard group's **absolute WER reduction** is larger (4.33 vs 1.53 pp), while its **relative WER reduction** is smaller (21.52% vs 27.35%). This distinction is important when describing equity across difficult speakers.

### Test results by speech category

| Category | Recordings | Reference words | Zero-shot WER | E3_L2 WER | Reduction (pp) | Relative reduction |
|---|---:|---:|---:|---:|---:|---:|

| Digital Assistant Commands | 9,689 | 57,511 | 11.48% | **5.47%** | 6.01 pp | 52.37% |

| Novel Sentences | 3,246 | 43,421 | 7.88% | **6.85%** | 1.03 pp | 13.07% |

| Spontaneous Speech Prompts | 1,552 | 82,327 | 7.67% | **7.58%** | 0.09 pp | 1.14% |


**Key finding:** Gains are uneven. Commands improved **52.37% relative**, Novel Sentences **13.07%**, while Spontaneous Speech Prompts improved only **1.14% relative**. Although spontaneous clips are only ~11% of recordings, they contain ~45% of reference words, so their small gain is relevant for real-world accessibility. The command-category improvement accounts for about **87% of the total pooled-WER reduction in percentage points** when weighted by the reference-word counts. This is an arithmetic decomposition, not a causal explanation.

## 6. Test results by audio duration

| Duration | Recordings | Zero-shot WER | E3_L2 WER | Absolute change |
|---|---:|---:|---:|---:|

| 0-30s | 13,940 | 8.90% | **5.90%** | −3.00 pp |

| 30-60s | 412 | 8.97% | **8.77%** | −0.19 pp |

| 60-120s | 123 | 9.25% | **9.23%** | −0.03 pp |

| >120s | 12 | 6.55% | **15.54%** | +9.00 pp |


Almost all recordings are 0–30 seconds (13,940/14,487; **96.2% of clips**). They improved markedly. Improvements for 30–120-second recordings are small, and the very-long group (**12 clips over 120 seconds**) **worsened from 6.55% to 15.54% WER**. This subgroup is very small; inspect longer-form decoding behavior before drawing general conclusions. In particular, the shared `max_new_tokens=512` limit may affect long transcriptions, but the current data cannot establish it as the cause.

## 7. Error taxonomy and recurring-error proxies

| Word alignment error | Zero-shot count | E3_L2 count | Absolute count change | Relative count change |
|---|---:|---:|---:|---:|

| Substitutions | 8,843 | 6,470 | -2,373 | -26.8% |

| Deletions | 5,225 | 3,475 | -1,750 | -33.5% |

| Insertions | 2,269 | 2,415 | +146 | +6.4% |


**Interpretation:** Most of the WER improvement comes from reducing **substitutions and deletions**. However, **insertions increase** (2,269 → 2,415), so the model does not improve every error type. For spontaneous speech in particular, substitutions (2,832 → 2,956) and insertions (727 → 1,160) increase while deletions decrease (2,755 → 2,126), resulting in nearly unchanged overall WER.

| Heuristic (utterances) | Zero-shot | E3_L2 |
|---|---:|---:|
| Adjacent repeated three-word sequences | 53 | 58 |
| Insertion-heavy utterances | 83 | 96 |

These are **heuristic proxies, not confirmed hallucination labels**. Recurring lexical examples are saved privately as `recurring_word_errors_PRIVATE.csv`, and should not be published without partner authorization.

## 8. Runtime, GPU memory and model artifact footprint

### Final test inference wall time (includes model load and audio metadata scanning)

| Model | Wall time | Avg. seconds/recording | Overall real-time factor |
|---|---:|---:|---:|

| Zero-shot | 3h 13m 14s | 0.80 s | 0.094 |

| E3_L2 | 5h 08m 17s | 1.28 s | 0.150 |


E3_L2 inference takes about **1.60×** as much end-to-end wall time per recording as zero-shot (**1.28 vs 0.80 seconds**), under the measured run setup. Timings are not pure warmed-model forward latency and should not be labeled as deployment API latency.

### Logged training memory and selected adapter size

| Configuration | Peak allocated GPU memory | Logged peak reserved GPU memory | Best adapter size |
|---|---:|---:|---:|

| E3_L1 | 7.99 GB | 21.49 GB | 25.73 MB |

| E3_L2 | 8.27 GB | 21.53 GB | 38.33 MB |

| E4_L1 | 7.72 GB | 15.32 GB | 25.73 MB |

| E4_L2 | 8.00 GB | 15.37 GB | 38.33 MB |


**GPU logging caution:** The E3 reported **reserved** values (~21.5 GB) are larger than the 12 GB RTX 4070 reported for an earlier training environment. Verify the actual GPU model, metric units, and logging code before using those reserved values to specify minimum hardware. The **allocated** values (~8 GB) are the direct reported tensor allocation peaks; they do not capture all CUDA/process overhead. No separately measured inference peak-memory profile or reliable training wall times were provided.

## 9. Reproducibility / provenance

- Data partition: 221 Train speakers, 25 Validation speakers, 35 Test speakers; test contains **14,487** recordings. The final script verified no speaker/audio overlap among the three split manifests.
- Frozen model: `E3_L2`, **checkpoint 1000**, validation-selected with `overall_wer` before test. Selected PEFT adapter at `runs/hard_threshold_l2_2000_unlimited_fastval_20261206_111551_13623/checkpoint_selection/best-adapter/`.
- Final test outputs (private local directory): `runs/final_care20_test_20261208_004624_13750/`, including `FINAL_AGGREGATE_RESULTS.json`, `FINAL_REPORT.md`, `comparison/`, and `error_analysis_summary.json`.
- Four-way development run: `runs/e3_e4_matched_val1000_20261207_161550_13680/`.
- Training result directories: E3_L1 `runs/hard_threshold_l1_2000_unlimited_fastval_20261206_213552_13646/`; E3_L2 as above; E4_L1 `runs/continuous_l1_2000_unlimited_20261202_203618_13575/`; E4_L2 `runs/continuous_l2_2000_unlimited_20261129_185634_13208/`.
- Runtime environment recorded in final aggregate JSON: **Python 3.12.10, Windows 11, PyTorch 2.6.0+cu124, qwen-asr 0.0.6, transformers 4.57.6, peft 0.22.0, bitsandbytes 0.50.2, accelerate 1.12.0, jiwer 4.0.0**. Dataset/source SHA256 values are recorded in the JSON for future verification.
- Keep private speaker IDs, raw audio, normalized transcript predictions, lexical-error examples and model weights in authorized partner storage, not in a public Git repository.

## 10. Interpretation, limitations and recommendations

**Supported final finding:** The frozen, validation-selected E3_L2 model substantially improves recognition on a speaker-disjoint Parkinson's speech **test** set, reducing pooled WER by 24.34% relative and helping 34 of 35 speakers. The strongest gains are in digital assistant commands; spontaneous and long-form recordings remain limitations. The model also increases insertion errors and takes longer to infer.

**Limitations:** Only one training seed per configuration; no bootstrap uncertainty or statistical significance estimate; clinical symptom severity was not used to define hard speakers; possible decoding-length effects for long clips; warm inference peak-memory and isolated model latency not measured. Crucially, the other three adapters were **not** evaluated on the final independent test set, so their test-set ranking is unknown. Do not tune or re-select checkpoints based on this locked test.

**Care2.0 handoff recommendation:** Package the **frozen E3_L2 step-1000 adapter**, reusable data preparation, training, inference and evaluation code, these aggregate results, run configurations and pinned environment versions. Prioritize future work on spontaneous/long-form recognition and insertion/repetition behavior, using a *new* development set rather than optimizing on the final test split.

### Report-ready research takeaway

> We evaluated four QLoRA adaptation configurations combining hard-threshold or continuous difficulty-aware speaker sampling with decoder-only or encoder-and-decoder LoRA. On a controlled 1,000-utterance development subset, hard-threshold sampling with encoder-and-decoder LoRA (E3_L2) achieved the lowest WER (7.78%, compared with 11.64% zero-shot). The selected E3_L2 checkpoint was then frozen and evaluated on an independent 14,487-utterance test set from 35 previously unseen speakers. It reduced WER from **8.91% to 6.74% (24.34% relative improvement)** and CER from **5.05% to 4.10%**, improving recognition for **34/35 speakers**, including **8/9 difficult speakers**. Improvements were strongest for digital assistant commands (52.37% relative WER reduction), while spontaneous speech and long-form transcription remained challenging.
