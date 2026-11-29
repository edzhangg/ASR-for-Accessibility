#!/usr/bin/env python3
r"""Independent Qwen3-ASR LoRA evaluation for the PD fine-tuning pipeline.

No imports or function calls from the team's old ASR baseline / comparison scripts.

Commands
--------
1. infer (GPU): evaluate either a zero-shot Qwen model or its PEFT LoRA adapter.
   Writes scored_predictions.jsonl, summary.json, run_config.json, errors.jsonl.
2. compare (CPU): compare two existing scored_predictions.jsonl outputs on
   IDENTICAL utterances; compute overall, per-speaker, hard/other, category,
   and duration-bucket WER/CER. Also accepts older team's scored JSONLs.
3. select-best (GPU): evaluate all available checkpoint-N adapters on the same
   validation subset, rank by preselected metric (overall WER by default), and
   copy the winning PEFT adapter to a private, persistent best-adapter folder.

Metric definitions are intentionally the same as the prior team baseline:
  EnglishTextNormalizer on BOTH transcript and prediction;
  corpus WER = jiwer.process_words(refs, hyps).wer * 100;
  corpus CER = jiwer.cer(refs, hyps) * 100.
We never average per-utterance WER to obtain corpus WER.

All data/results are PRIVATE. Never commit audio, manifests, speaker IDs,
predictions, adapters or results to a public repository.

From repository root (PowerShell):
  python .\fine-tuning-pipeline\evaluate.py infer --manifest .\data\pd_prepared\val.jsonl --audio-root "C:\\SAP_downsampled_database" --out .\runs\my_zero_shot --max-utts 20
  python .\fine-tuning-pipeline\evaluate.py infer --manifest .\data\pd_prepared\val.jsonl --audio-root "C:\\SAP_downsampled_database" --adapter .\runs\my_train\adapter-final --out .\runs\my_adapted --max-utts 20
  python .\fine-tuning-pipeline\evaluate.py compare --baseline .\runs\my_zero_shot --finetuned .\runs\my_adapted --out .\runs\my_comparison

GPU inference must be smoke-tested on your installed qwen-asr / PEFT versions;
CPU comparison and metric aggregation can be independently unit-tested.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

DEFAULT_MODEL = "Qwen/Qwen3-ASR-1.7B"
NORMALIZER_NAME = "whisper_normalizer.english.EnglishTextNormalizer"
TRAINING_PREFIX = "language English<asr_text>"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSONL without printing private record content on errors."""
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of input") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object on line {line_number} of input")
            rows.append(record)
    if not rows:
        raise ValueError("Input JSONL contains no records")
    return rows


def json_write(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_write(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fresh_output_dir(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError("Output directory must be new or empty; use another --out")
    path.mkdir(parents=True, exist_ok=True)
    (path / ".gitignore").write_text("*\n", encoding="utf-8")


def digest_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def audio_key(path: str) -> str:
    return path.strip().replace("\\", "/").casefold()


def resolve_audio(row: dict, root: Path | None) -> str:
    """Optionally repair relocated PD paths using the original audio_relpath."""
    if root is None:
        return row["audio_path"]
    rel = row.get("audio_relpath")
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("--audio-root requires audio_relpath in every manifest row")
    relative = PurePosixPath(rel.replace("\\", "/"))
    if (relative.is_absolute() or not relative.parts or
            any(p in (".", "..") or ":" in p for p in relative.parts)):
        raise ValueError("Unsafe audio_relpath")
    resolved = root.joinpath(*relative.parts).resolve()
    if root not in resolved.parents:
        raise ValueError("Audio path escaped --audio-root")
    return str(resolved)


def load_eval_manifest(path: Path, split: str, audio_root: Path | None) -> list[dict]:
    rows = read_jsonl(path)
    seen = set()
    result = []
    for row in rows:
        if any(not isinstance(row.get(k), str) or not row[k].strip()
               for k in ("audio_path", "speaker_id", "text")):
            raise ValueError("Eval manifest requires nonempty audio_path, speaker_id, text")
        if row["text"].startswith(TRAINING_PREFIX):
            raise ValueError("Use ORIGINAL PD val/test manifest, NOT prefixed Qwen training text")
        if row.get("split", split) != split:
            raise ValueError("Eval manifest contains an unexpected split")
        fixed = dict(row)
        fixed["audio_path"] = resolve_audio(row, audio_root)
        key = audio_key(fixed["audio_path"])
        if key in seen:
            raise ValueError("Duplicate audio recording in evaluation manifest")
        seen.add(key)
        result.append(fixed)
    return result


def score_rows(rows: list[dict]) -> dict[str, Any]:
    """Independent reproduction of the team's corpus-level jiwer WER/CER logic.

    ref_norm/hyp_norm MUST already have the identical EnglishTextNormalizer applied.
    The lists, not average of per-utterance scores, are passed to jiwer.
    """
    if not rows:
        return {"n": 0, "wer": None, "cer": None, "ref_words": 0,
                "substitutions": 0, "deletions": 0, "insertions": 0}
    try:
        import jiwer
    except ImportError as exc:
        raise RuntimeError("Install metrics dependency: python -m pip install jiwer") from exc
    refs = [r["ref_norm"] for r in rows]
    hyps = [r["hyp_norm"] for r in rows]
    if any(not isinstance(x, str) for x in refs + hyps):
        raise ValueError("Normalized reference/hypothesis must be strings")
    if any(not ref.strip() for ref in refs):
        raise ValueError("Empty normalized reference: exclude this record consistently")
    words = jiwer.process_words(refs, hyps)
    ref_words = words.hits + words.substitutions + words.deletions
    return {
        "n": len(rows), "wer": 100.0 * words.wer,
        "cer": 100.0 * jiwer.cer(refs, hyps),
        "ref_words": ref_words, "substitutions": words.substitutions,
        "deletions": words.deletions, "insertions": words.insertions,
    }


def group_by(rows: Iterable[dict], field: str) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        result[str(row.get(field) or "MISSING")].append(row)
    return dict(result)


def model_summary(rows: list[dict]) -> dict:
    """For each model, output the same main fields as the team's baseline summary."""
    per_speaker = {k: score_rows(v) for k, v in group_by(rows, "speaker_id").items()}
    by_category = {k: score_rows(v) for k, v in group_by(rows, "category").items()}
    speaker_wers = [v["wer"] for v in per_speaker.values() if v["wer"] is not None]
    return {
        "overall": score_rows(rows),
        "by_category": by_category, "per_speaker": per_speaker,
        "mean_speaker_wer": statistics.mean(speaker_wers) if speaker_wers else None,
        "median_speaker_wer": statistics.median(speaker_wers) if speaker_wers else None,
    }


def duration_group(duration: float) -> str:
    if duration <= 30:
        return "0-30s"
    if duration <= 60:
        return "30-60s"
    if duration <= 120:
        return "60-120s"
    return ">120s"


def infer(args: argparse.Namespace) -> None:
    """Load qwen-asr once and independently transcribe eligible validation audio."""
    if args.adapter and not (args.adapter / "adapter_config.json").is_file():
        raise ValueError("--adapter must contain adapter_config.json")
    root = args.audio_root.resolve() if args.audio_root else None
    if root is not None and not root.is_dir():
        raise ValueError("--audio-root is not a directory")
    all_rows = load_eval_manifest(args.manifest, args.split, root)

    # Prepare/limit the exact eligible set BEFORE sampling, consistent across arms.
    import soundfile as sf
    eligible = []
    excluded_long = 0
    for row in all_rows:
        path = Path(row["audio_path"])
        if not path.is_file():
            raise ValueError("An evaluation audio file is missing; check --audio-root")
        info = sf.info(str(path))  # reads WAV metadata; never decodes full audio
        if info.samplerate <= 0:
            raise ValueError("Invalid WAV sample rate")
        duration = info.frames / info.samplerate
        if args.max_duration > 0 and duration > args.max_duration:
            excluded_long += 1
            continue
        selected_row = dict(row)
        selected_row["duration_seconds"] = round(duration, 6)
        eligible.append(selected_row)
    if not eligible:
        raise ValueError("No eligible audio after --max-duration filtering")

    eligible.sort(key=lambda r: audio_key(r["audio_path"]))
    if args.max_utts > 0 and len(eligible) > args.max_utts:
        chosen = random.Random(args.seed).sample(eligible, args.max_utts)
        selected = sorted(chosen, key=lambda r: audio_key(r["audio_path"]))
    else:
        selected = eligible

    import torch
    from qwen_asr import Qwen3ASRModel
    from whisper_normalizer.english import EnglishTextNormalizer
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this Qwen inference mode")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    load_options = {"dtype": dtype, "device_map": {"": 0},
                    "max_inference_batch_size": 1, "max_new_tokens": args.max_new_tokens}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        )

    print(f"Loading Qwen; adapter={'yes' if args.adapter else 'no'}; "
          f"eligible={len(eligible)}, selected={len(selected)}", flush=True)
    wrapper = Qwen3ASRModel.from_pretrained(args.model_id, **load_options)
    if args.adapter:
        from peft import PeftModel
        # train.py saved the adapter on wrapper.model (the OUTER ASR model).
        wrapper.model = PeftModel.from_pretrained(
            wrapper.model, str(args.adapter), is_trainable=False)
    wrapper.model.eval()
    normalizer = EnglishTextNormalizer()

    fresh_output_dir(args.out)
    json_write(args.out / "run_config.json", {
        "backend": "qwen-asr", "model_id": args.model_id,
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "split": args.split, "manifest": str(args.manifest.resolve()),
        "manifest_sha256": digest_file(args.manifest),
        "seed": args.seed, "max_utts": args.max_utts,
        "max_duration": args.max_duration, "max_new_tokens": args.max_new_tokens,
        "load_in_4bit": args.load_in_4bit, "normalizer": NORMALIZER_NAME,
        "n_manifest": len(all_rows), "n_eligible": len(eligible),
        "n_excluded_long": excluded_long,
    })

    scored = []
    errors = Counter()
    with (args.out / "scored_predictions.jsonl").open("w", encoding="utf-8") as output, \
         (args.out / "errors.jsonl").open("w", encoding="utf-8") as error_stream:
        for index, row in enumerate(selected, 1):
            try:
                with torch.inference_mode():
                    transcriptions = wrapper.transcribe(
                        audio=[row["audio_path"]], language="English")
                if len(transcriptions) != 1 or not isinstance(transcriptions[0].text, str):
                    raise RuntimeError("Expected one text transcription from qwen-asr")
                reference = normalizer(row["text"])
                if not reference.strip():
                    raise ValueError("Empty normalized reference")
                hypothesis = transcriptions[0].text
                item = {
                    "audio_path": row["audio_path"],
                    "speaker_id": row["speaker_id"],
                    "category": row.get("category", "MISSING"),
                    "text": row["text"], "hyp": hypothesis,
                    "ref_norm": reference, "hyp_norm": normalizer(hypothesis),
                    "duration_seconds": row["duration_seconds"],
                }
                output.write(json.dumps(item, ensure_ascii=False) + "\n")
                scored.append(item)
            except Exception as exc:
                errors[type(exc).__name__] += 1
                # Error details stay private; do not leak transcripts/paths to console.
                error_stream.write(json.dumps({
                    "audio_path": row["audio_path"],
                    "error_type": type(exc).__name__,
                }, ensure_ascii=False) + "\n")
            if index == 1 or index % 20 == 0 or index == len(selected):
                print(f"{index}/{len(selected)} processed; {len(scored)} scored", flush=True)
    if not scored:
        raise RuntimeError("All inference requests failed; check local errors.jsonl")
    summary = model_summary(scored)
    summary.update({
        "model_id": args.model_id, "backend": "qwen-asr",
        "n_selected": len(selected), "n_predicted": len(scored),
        "n_unpredicted": len(selected) - len(scored),
        "n_eligible": len(eligible), "excluded_over_duration": excluded_long,
        "failures": dict(errors),
    })
    json_write(args.out / "summary.json", summary)
    print(f"Finished: {len(scored)}/{len(selected)} scored; "
          f"WER={summary['overall']['wer']:.2f}%, CER={summary['overall']['cer']:.2f}%")
    if len(scored) < len(selected):
        print("WARNING: incomplete coverage; fix failures before strict comparison")
    print(f"Private outputs: {args.out}")


def find_scored(path: Path) -> Path:
    if path.is_file():
        if path.name != "scored_predictions.jsonl":
            raise ValueError("Input file must be named scored_predictions.jsonl")
        return path
    paths = [path / "scored_predictions.jsonl",
             path / "qwen" / "scored_predictions.jsonl",
             path / "eval_val" / "qwen" / "scored_predictions.jsonl",
             path / "eval_test" / "qwen" / "scored_predictions.jsonl"]
    found = [p for p in paths if p.is_file()]
    if len(found) != 1:
        raise ValueError("Could not uniquely locate scored_predictions.jsonl; pass exact file")
    return found[0]


def read_scored(path: Path) -> dict[str, dict]:
    indexed = {}
    for row in read_jsonl(path):
        if any(not isinstance(row.get(k), str) for k in
               ("audio_path", "speaker_id", "ref_norm", "hyp_norm")):
            raise ValueError("Scored records need audio_path, speaker_id, ref_norm, hyp_norm")
        key = audio_key(row["audio_path"])
        if key in indexed:
            raise ValueError("Duplicate scored audio path")
        indexed[key] = row
    return indexed


def read_run_config(scored_file: Path) -> dict:
    """Only settings written by THIS evaluator guarantee compatible semantics."""
    cfg = scored_file.parent / "run_config.json"
    if not cfg.is_file():
        return {}
    record = json.loads(cfg.read_text(encoding="utf-8"))
    return record if isinstance(record, dict) else {}


def comparison_metrics(label: str, base: list[dict], tuned: list[dict]) -> dict:
    b, t = score_rows(base), score_rows(tuned)
    improvement = b["wer"] - t["wer"]
    return {
        "group": label, "recordings": len(base),
        "speakers": len({r["speaker_id"] for r in base}),
        "baseline_wer": b["wer"], "finetuned_wer": t["wer"],
        "wer_reduction_pp": improvement,
        "relative_wer_reduction_pct": (100 * improvement / b["wer"] if b["wer"] else None),
        "baseline_cer": b["cer"], "finetuned_cer": t["cer"],
        "baseline_substitutions": b["substitutions"],
        "baseline_deletions": b["deletions"],
        "baseline_insertions": b["insertions"],
        "finetuned_substitutions": t["substitutions"],
        "finetuned_deletions": t["deletions"],
        "finetuned_insertions": t["insertions"],
        "reference_words": b["ref_words"],
    }


def fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def compare(args: argparse.Namespace) -> None:
    """Paired CPU-only analysis; no Qwen, CUDA, WAV or old evaluator imports."""
    baseline_path = find_scored(args.baseline)
    finetuned_path = find_scored(args.finetuned)
    baseline, finetuned = read_scored(baseline_path), read_scored(finetuned_path)
    base_cfg, tuned_cfg = read_run_config(baseline_path), read_run_config(finetuned_path)

    # Config mismatch is a study-design problem. Enforce when available in BOTH.
    comparable_fields = ("backend", "model_id", "manifest_sha256", "split",
                         "seed", "max_utts", "max_duration", "max_new_tokens",
                         "load_in_4bit", "normalizer")
    mismatches = [k for k in comparable_fields if k in base_cfg and k in tuned_cfg
                  and base_cfg[k] != tuned_cfg[k]]
    if mismatches and not args.allow_config_mismatch:
        raise ValueError("Evaluation config differs in: " + ", ".join(mismatches) +
                         "; fix settings or explicitly use --allow-config-mismatch")

    common = sorted(baseline.keys() & finetuned.keys())
    if not common:
        raise ValueError("No matched recordings: check manifest paths and split")
    # Exact comparison normally requires every scored utterance to match.
    incomplete = len(common) != len(baseline) or len(common) != len(finetuned)
    if base_cfg and "n_eligible" in base_cfg and base_cfg.get("max_utts") == 0:
        incomplete |= len(common) != base_cfg["n_eligible"]
    if tuned_cfg and "n_eligible" in tuned_cfg and tuned_cfg.get("max_utts") == 0:
        incomplete |= len(common) != tuned_cfg["n_eligible"]
    for folder, config in ((baseline_path.parent, base_cfg), (finetuned_path.parent, tuned_cfg)):
        summary_file = folder / "summary.json"
        if summary_file.exists():
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            selected = summary.get("n_selected")
            if isinstance(selected, int) and len(common) != selected:
                incomplete = True
    if incomplete and not args.allow_partial:
        raise ValueError("Coverage differs / incomplete. Fix inference or pass --allow-partial "
                         "to explicitly analyze only matched successful recordings")

    for key in common:
        b, t = baseline[key], finetuned[key]
        if (b["speaker_id"] != t["speaker_id"] or
                b["ref_norm"] != t["ref_norm"] or
                b.get("category", "MISSING") != t.get("category", "MISSING")):
            raise ValueError("Matched recordings disagree on speaker/reference/category")

    base_rows = [baseline[k] for k in common]
    tuned_rows = [finetuned[k] for k in common]
    b_speakers = group_by(base_rows, "speaker_id")
    t_speakers = group_by(tuned_rows, "speaker_id")
    if len(b_speakers) < 2:
        raise ValueError("Hard speaker analysis requires at least 2 matched speakers")
    ranking = sorted(b_speakers, key=lambda s: (-score_rows(b_speakers[s])["wer"], s))
    hard_count = math.ceil(len(ranking) * args.hard_fraction)
    if hard_count >= len(ranking):
        raise ValueError("Hard fraction leaves no other speakers")
    hard = set(ranking[:hard_count])

    overall = comparison_metrics("overall", base_rows, tuned_rows)
    per_speaker = []
    for sid in sorted(b_speakers):
        item = comparison_metrics(sid, b_speakers[sid], t_speakers[sid])
        item["speaker_id"] = sid
        item["group"] = "hard" if sid in hard else "other"
        per_speaker.append(item)

    hard_other = []
    for label, is_hard in (("hard", True), ("other", False)):
        indices = [i for i, r in enumerate(base_rows) if (r["speaker_id"] in hard) == is_hard]
        if indices:
            hard_other.append(comparison_metrics(label,
                [base_rows[i] for i in indices], [tuned_rows[i] for i in indices]))

    by_category = []
    for category, rows in sorted(group_by(base_rows, "category").items()):
        by_category.append(comparison_metrics(category, rows,
            [tuned_rows[i] for i, r in enumerate(base_rows)
             if str(r.get("category") or "MISSING") == category]))

    # Duration buckets are only reported if all matched records have durations.
    by_duration = []
    durations = []
    for b, t in zip(base_rows, tuned_rows):
        d = b.get("duration_seconds", t.get("duration_seconds"))
        if not isinstance(d, (int, float)) or not math.isfinite(d) or d < 0:
            durations = []
            break
        if ("duration_seconds" in b and "duration_seconds" in t and
                abs(b["duration_seconds"] - t["duration_seconds"]) > 0.01):
            raise ValueError("Duration mismatch between paired recordings")
        durations.append(float(d))
    if durations:
        for label in ("0-30s", "30-60s", "60-120s", ">120s"):
            indices = [i for i, d in enumerate(durations) if duration_group(d) == label]
            if indices:
                by_duration.append(comparison_metrics(label,
                    [base_rows[i] for i in indices], [tuned_rows[i] for i in indices]))

    improved = sum(row["wer_reduction_pp"] > 0 for row in per_speaker)
    worsened = sum(row["wer_reduction_pp"] < 0 for row in per_speaker)
    unchanged = len(per_speaker) - improved - worsened
    hard_improved = sum(row["wer_reduction_pp"] > 0 and row["group"] == "hard"
                        for row in per_speaker)
    report = {
        "overall": overall, "hard_other": hard_other,
        "by_category": by_category, "by_duration": by_duration,
        "speaker_count": len(per_speaker), "hard_speaker_count": hard_count,
        "speakers_improved": improved, "speakers_worsened": worsened,
        "speakers_unchanged": unchanged, "hard_speakers_improved": hard_improved,
        "mean_speaker_wer_baseline": statistics.mean(r["baseline_wer"] for r in per_speaker),
        "mean_speaker_wer_finetuned": statistics.mean(r["finetuned_wer"] for r in per_speaker),
        "median_speaker_improvement_pp": statistics.median(r["wer_reduction_pp"] for r in per_speaker),
        "coverage": {
            "baseline_scored": len(baseline), "finetuned_scored": len(finetuned),
            "matched_scored": len(common), "partial_comparison": incomplete,
            "config_mismatches": mismatches,
            "hard_definition": f"top {args.hard_fraction:.0%} of MATCHED baseline speakers by zero-shot WER",
            "note": "WER/CER are corpus-level jiwer metrics over matched successful utterances. "
                    "Only compare identical model/backend/decoding settings.",
        },
    }

    fresh_output_dir(args.out)
    json_write(args.out / "comparison_summary.json", report)
    fields = list(overall)
    csv_write(args.out / "overall.csv", [overall], fields)
    csv_write(args.out / "per_speaker.csv", per_speaker, fields + ["speaker_id"])
    csv_write(args.out / "hard_other.csv", hard_other, fields)
    csv_write(args.out / "per_category.csv", by_category, fields)
    csv_write(args.out / "per_duration.csv", by_duration, fields)

    lines = [
        "# Qwen LoRA Evaluation — Paired Report", "",
        f"Matched recordings: **{len(common):,}**  ",
        f"Baseline WER: **{fmt(overall['baseline_wer'])}%**  ",
        f"Fine-tuned WER: **{fmt(overall['finetuned_wer'])}%**  ",
        f"WER reduction: **{fmt(overall['wer_reduction_pp'])} pp** "
        f"(**{fmt(overall['relative_wer_reduction_pct'])}% relative**)  ",
        f"Speakers improved: **{improved}/{len(per_speaker)}**  ",
        f"Hard speakers improved: **{hard_improved}/{hard_count}**", "",
        "## Hard/Other", "",
        "| Group | N | Baseline WER | Fine-tuned WER | Reduction (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in hard_other:
        lines.append(f"| {item['group']} | {item['recordings']} | "
                     f"{fmt(item['baseline_wer'])}% | {fmt(item['finetuned_wer'])}% | "
                     f"{fmt(item['wer_reduction_pp'])} |")
    lines += ["", "## By category", "", "| Category | N | Baseline WER | Fine-tuned WER | Reduction (pp) |",
              "|---|---:|---:|---:|---:|"]
    for item in by_category:
        lines.append(f"| {item['group']} | {item['recordings']} | "
                     f"{fmt(item['baseline_wer'])}% | {fmt(item['finetuned_wer'])}% | "
                     f"{fmt(item['wer_reduction_pp'])} |")
    lines += ["", "## Caveats", "",
              "- A positive WER reduction means the adapted model improved.",
              "- Hard/other is ranked by evaluation zero-shot speaker WER, not clinical severity.",
              "- Training difficulty WER must never be calculated from val/test labels.",
              "- Outputs may contain restricted speaker IDs; do not commit them."]
    if incomplete:
        lines.append("- **WARNING:** partial coverage; metrics use only matched successes.")
    if mismatches:
        lines.append("- **WARNING:** inference configuration differs: " + ", ".join(mismatches))
    (args.out / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Matched {len(common)}; WER {fmt(overall['baseline_wer'])}% -> "
          f"{fmt(overall['finetuned_wer'])}%; "
          f"relative reduction {fmt(overall['relative_wer_reduction_pct'])}%")
    print(f"Speakers improved {improved}/{len(per_speaker)}; hard {hard_improved}/{hard_count}")
    if incomplete:
        print("WARNING: compared matched successful subset only")
    print(f"Private comparison reports: {args.out}")


# ---------------------------------------------------------------------------
# Checkpoint model selection (GPU inference + existing, independent metrics)
# ---------------------------------------------------------------------------


def checkpoint_candidates(train_run: Path, steps: list[int] | None = None,
                          expected_count: int = 0) -> list[tuple[int, Path, Path]]:
    """Return (global_step, checkpoint_dir, PEFT_adapter_dir), sorted by step.

    Qwen/PEFT Trainer usually saves adapters directly in checkpoint-N. Some
    PEFT configurations create one adapter-named subfolder; support both.
    Never mistake a full-model file for a PEFT adapter.
    """
    import re
    if not train_run.is_dir():
        raise ValueError("--train-run does not exist or is not a directory")
    paths = []
    for checkpoint in train_run.iterdir():
        match = re.fullmatch(r"checkpoint-(\d+)", checkpoint.name)
        if match and checkpoint.is_dir():
            paths.append((int(match.group(1)), checkpoint))
    paths.sort(key=lambda pair: pair[0])
    if not paths:
        raise ValueError("No checkpoint-N folders found inside --train-run")
    if expected_count and len(paths) != expected_count:
        raise ValueError(
            f"Found {len(paths)} saved checkpoints, expected {expected_count}. "
            "Some may have been pruned by --save-total-limit; deleted ones "
            "cannot be evaluated."
        )
    if steps:
        selected = set(steps)
        missing = selected - {step for step, _ in paths}
        if missing:
            raise ValueError(f"Requested checkpoint steps not found: {sorted(missing)}")
        paths = [(step, path) for step, path in paths if step in selected]
    candidates = []
    for step, checkpoint in paths:
        sources = [checkpoint] + sorted(p for p in checkpoint.iterdir() if p.is_dir())
        adapters = [p for p in sources
                    if (p / "adapter_config.json").is_file() and
                    any((p / name).is_file() for name in
                        ("adapter_model.safetensors", "adapter_model.bin"))]
        if len(adapters) != 1:
            raise ValueError(
                f"{checkpoint.name}: expected exactly one loadable PEFT adapter, "
                f"found {len(adapters)}; inspect checkpoint structure locally"
            )
        state_file = checkpoint / "trainer_state.json"
        if state_file.is_file():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            if int(state.get("global_step", -1)) != step:
                raise ValueError(f"{checkpoint.name}: trainer_state global_step mismatch")
        candidates.append((step, checkpoint, adapters[0]))
    return candidates


def verified_zero_shot_baseline(baseline: Path, args: argparse.Namespace) -> Path:
    """Do not reuse an external baseline with incompatible evaluation settings."""
    scored = find_scored(baseline)
    config = read_run_config(scored)
    expected = {
        "backend": "qwen-asr", "model_id": args.model_id,
        "manifest_sha256": digest_file(args.manifest), "split": "val",
        "seed": args.seed, "max_utts": args.max_utts,
        "max_duration": args.max_duration,
        "max_new_tokens": args.max_new_tokens,
        "load_in_4bit": args.load_in_4bit,
        "normalizer": NORMALIZER_NAME, "adapter": None,
    }
    mismatches = [key for key, value in expected.items() if key not in config or config[key] != value]
    if mismatches:
        raise ValueError(
            "The supplied zero-shot baseline cannot be reused: missing/different "
            "configuration fields: " + ", ".join(mismatches) +
            ". Run select-best without --baseline for a new matched baseline."
        )
    return scored


def copy_peft_adapter(source: Path, destination: Path) -> None:
    """Preserve the selected adapter independently of Trainer checkpoint pruning."""
    import shutil
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source / "adapter_config.json", destination / "adapter_config.json")
    weight_files = [source / name for name in
                    ("adapter_model.safetensors", "adapter_model.bin")
                    if (source / name).is_file()]
    if len(weight_files) != 1:
        raise ValueError("Best checkpoint must have exactly one PEFT weights file")
    shutil.copy2(weight_files[0], destination / weight_files[0].name)


def select_best(args: argparse.Namespace) -> None:
    """Rank saved LoRA checkpoints on identical held-out VALIDATION audio.

    Only the available checkpoint-N folders are ranked. This does not perform
    validation inside Trainer and does not evaluate the held-out test split.
    """
    candidates = checkpoint_candidates(args.train_run, args.steps, args.expected_checkpoints)
    training_metadata = args.train_run / "training_config.json"
    if training_metadata.is_file():
        metadata = json.loads(training_metadata.read_text(encoding="utf-8"))
        trained_model = metadata.get("model_id")
        if trained_model and trained_model != args.model_id:
            raise ValueError("Checkpoint base model differs from --model-id; "
                             "use the exact model used in training")
        if metadata.get("backend") not in (None, "qwen"):
            raise ValueError("Only checkpoints trained with the Qwen backend are supported")
        params = metadata.get("parameters") or {}
        if ("load_in_4bit" in params and
                int(params["load_in_4bit"]) != args.load_in_4bit):
            print("WARNING: inference quantization differs from checkpoint training", flush=True)
        expected_steps = int(params.get("max_steps", 0))
        save_interval = int(params.get("save_steps", 0))
        if save_interval > 0 and expected_steps > 0:
            expected_saves = expected_steps // save_interval
            if len(candidates) < expected_saves and args.steps is None:
                print(f"WARNING: Only {len(candidates)} checkpoint(s) available from "
                      f"{expected_saves} scheduled saves. --save-total-limit may have "
                      "pruned older checkpoints; selection cannot include them.", flush=True)
    if not args.manifest.is_file():
        raise ValueError("--manifest not found")
    if args.audio_root is not None and not args.audio_root.is_dir():
        raise ValueError("--audio-root is not a directory")
    # Parse/check before making output files, so a missing checkpoint fails fast.
    baseline_path = (verified_zero_shot_baseline(args.baseline, args)
                     if args.baseline is not None else None)
    if args.out.resolve() == args.train_run.resolve():
        raise ValueError("--out must not be the training run directory")
    fresh_output_dir(args.out)

    common_infer = dict(
        manifest=args.manifest, audio_root=args.audio_root, split="val",
        model_id=args.model_id, max_utts=args.max_utts,
        max_duration=args.max_duration, max_new_tokens=args.max_new_tokens,
        load_in_4bit=args.load_in_4bit, seed=args.seed,
    )
    if baseline_path is None:
        print("\n[select-best] Evaluating zero-shot reference once", flush=True)
        infer(argparse.Namespace(**common_infer, adapter=None,
                                 out=args.out / "baseline"))
        baseline_path = find_scored(args.out / "baseline")
    baseline_summary = baseline_path.parent / "summary.json"
    if not baseline_summary.is_file():
        raise ValueError("Baseline summary.json not found; coverage cannot be verified")
    baseline_stats = json.loads(baseline_summary.read_text(encoding="utf-8"))
    if baseline_stats.get("n_predicted") != baseline_stats.get("n_selected"):
        raise ValueError("Zero-shot inference has incomplete coverage; cannot select best reliably")

    rows: list[dict[str, Any]] = []
    print(f"[select-best] Evaluating {len(candidates)} saved checkpoint(s) "
          f"on {baseline_stats['n_selected']} matched validation recordings", flush=True)
    for index, (step, checkpoint, adapter) in enumerate(candidates, 1):
        print(f"\n[select-best] {index}/{len(candidates)}: {checkpoint.name}", flush=True)
        candidate_out = args.out / "evaluations" / checkpoint.name
        infer(argparse.Namespace(**common_infer, adapter=adapter, out=candidate_out))
        candidate_stats = json.loads((candidate_out / "summary.json").read_text(encoding="utf-8"))
        if candidate_stats.get("n_predicted") != candidate_stats.get("n_selected"):
            raise ValueError(f"{checkpoint.name}: incomplete inference coverage; "
                             "selection stopped rather than biasing WER")

        paired_out = args.out / "comparisons" / checkpoint.name
        compare(argparse.Namespace(
            baseline=baseline_path, finetuned=candidate_out, out=paired_out,
            hard_fraction=args.hard_fraction, allow_partial=False,
            allow_config_mismatch=False,
        ))
        paired = json.loads((paired_out / "comparison_summary.json").read_text(encoding="utf-8"))
        if paired["coverage"]["partial_comparison"]:
            raise RuntimeError("Internal error: partial comparison was not rejected")
        overall = paired["overall"]
        hard = next((group for group in paired["hard_other"]
                     if group["group"] == "hard"), None)
        row = {
            "step": step, "checkpoint": checkpoint.name,
            "adapter_path": str(adapter.resolve()),
            "recordings": paired["coverage"]["matched_scored"],
            "speakers": paired["speaker_count"],
            "wer": overall["finetuned_wer"],
            "cer": overall["finetuned_cer"],
            "baseline_wer": overall["baseline_wer"],
            "wer_reduction_pp": overall["wer_reduction_pp"],
            "relative_wer_reduction_pct": overall["relative_wer_reduction_pct"],
            "hard_wer": hard["finetuned_wer"] if hard is not None else None,
            "mean_speaker_wer": paired["mean_speaker_wer_finetuned"],
            "speakers_improved": paired["speakers_improved"],
            "hard_speakers_improved": paired["hard_speakers_improved"],
        }
        rows.append(row)
        # Persist progress so successful results survive a later CUDA/inference error.
        json_write(args.out / "completed_checkpoint_metrics.json", rows)
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    key_field = {"overall_wer": "wer", "hard_wer": "hard_wer",
                 "mean_speaker_wer": "mean_speaker_wer"}[args.metric]
    if any(item[key_field] is None for item in rows):
        raise ValueError("Selected metric unavailable for at least one checkpoint")
    # Tie-break: lower overall CER, then earlier step. Set before inspecting results.
    rows.sort(key=lambda item: (item[key_field], item["cer"], item["step"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    best = rows[0]
    best_original_adapter = Path(best["adapter_path"])
    if args.copy_best:
        copy_peft_adapter(best_original_adapter, args.out / "best-adapter")
        best_adapter = (args.out / "best-adapter").resolve()
    else:
        best_adapter = best_original_adapter.resolve()

    csv_write(args.out / "checkpoint_rankings.csv", rows,
              ["rank", "step", "checkpoint", "recordings", "speakers", "wer", "cer",
               "hard_wer", "mean_speaker_wer", "baseline_wer", "wer_reduction_pp",
               "relative_wer_reduction_pct", "speakers_improved", "hard_speakers_improved",
               "adapter_path"])
    json_write(args.out / "best_checkpoint.json", {
        "selection_metric": args.metric, "best_checkpoint": best,
        "best_adapter_path": str(best_adapter), "original_training_dir": str(args.train_run.resolve()),
        "evaluated_checkpoint_steps": [step for step, _, _ in candidates],
        "available_checkpoint_count": len(candidates),
        "baseline_scored_path": str(baseline_path.resolve()),
        "validation_manifest_sha256": digest_file(args.manifest),
        "selection_settings": {
            "max_utts": args.max_utts, "max_duration": args.max_duration,
            "max_new_tokens": args.max_new_tokens, "seed": args.seed,
            "model_id": args.model_id, "load_in_4bit": args.load_in_4bit,
            "hard_fraction": args.hard_fraction,
            "baseline_reused": args.baseline is not None,
        },
    })
    (args.out / "best_adapter_path.txt").write_text(str(best_adapter) + "\n", encoding="utf-8")
    headers = ["# Best Qwen LoRA Checkpoint — Validation Selection", "",
               f"Selection metric (lower is better): **{args.metric}**  ",
               f"Validation recordings, strictly matched: **{best['recordings']}**  ",
               f"Saved checkpoints evaluated: **{len(rows)}**  ",
               f"Best checkpoint: **{best['checkpoint']}**  ",
               f"Best Overall WER: **{best['wer']:.2f}%**  ",
               f"Best Hard-Speaker WER: **{best['hard_wer']:.2f}%**  "
               if best['hard_wer'] is not None else "Best Hard-Speaker WER: N/A  ",
               f"Best adapter: `{best_adapter}`", "",
               "| Rank | Step | Overall WER | CER | Hard WER | Mean Speaker WER |",
               "|---:|---:|---:|---:|---:|---:|",]
    for row in rows:
        hard_text = "N/A" if row["hard_wer"] is None else f"{row['hard_wer']:.2f}%"
        headers.append(f"| {row['rank']} | {row['step']} | {row['wer']:.2f}% | "
                       f"{row['cer']:.2f}% | {hard_text} | {row['mean_speaker_wer']:.2f}% |")
    headers += ["", "## Interpretation", "",
                "- Checkpoint selection used only the held-out validation split; never the test split.",
                "- All checkpoints were evaluated with the same backend, decoding, reference normalization, and selected recordings.",
                "- Hard-speaker WER is computed on the same top-quartile zero-shot speakers for every checkpoint.",
                "- Only checkpoints still present in the training directory were evaluated; pruned checkpoints cannot be recovered.",
                "- This is post-training checkpoint selection, not Trainer's in-training load_best_model_at_end.",
                "- All output files contain restricted information; keep them private.", ""]
    (args.out / "selection_report.md").write_text("\n".join(headers), encoding="utf-8")
    print(f"\nBEST: {best['checkpoint']} | {args.metric}={best[key_field]:.2f}% | "
          f"Overall WER={best['wer']:.2f}% | CER={best['cer']:.2f}%")
    print(f"Best adapter: {best_adapter}")
    print(f"Private selection report: {args.out / 'selection_report.md'}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    i = sub.add_parser("infer", help="Transcribe val/test with Qwen or Qwen+LoRA (GPU)")
    i.add_argument("--manifest", required=True, type=Path,
                   help="ORIGINAL PD validation/test JSONL, not Qwen training JSONL")
    i.add_argument("--audio-root", type=Path,
                   help="Fix relocated audio_path using audio_relpath in manifest")
    i.add_argument("--split", choices=("val", "test"), default="val")
    i.add_argument("--final", action="store_true", help="Required before held-out test evaluation")
    i.add_argument("--adapter", type=Path, help="Optional PEFT adapter-final folder")
    i.add_argument("--model-id", default=DEFAULT_MODEL)
    i.add_argument("--out", required=True, type=Path, help="NEW PRIVATE output folder")
    i.add_argument("--max-utts", type=int, default=20, help="20=smoke; 0=full eligible split")
    i.add_argument("--max-duration", type=float, default=120.0,
                   help="Max seconds; 0 disables filter; must match across models")
    i.add_argument("--max-new-tokens", type=int, default=512)
    i.add_argument("--load-in-4bit", type=int, choices=(0, 1), default=1)
    i.add_argument("--seed", type=int, default=42)
    c = sub.add_parser("compare", help="Analyze two scored files without GPU/audio")
    c.add_argument("--baseline", type=Path, required=True,
                   help="Zero-shot run directory or scored_predictions.jsonl")
    c.add_argument("--finetuned", type=Path, required=True,
                   help="Adapted run directory or scored_predictions.jsonl")
    c.add_argument("--out", type=Path, required=True, help="NEW PRIVATE comparison folder")
    c.add_argument("--hard-fraction", type=float, default=0.25)
    c.add_argument("--allow-partial", action="store_true",
                   help="Explicitly compare common successes if some predictions are missing")
    c.add_argument("--allow-config-mismatch", action="store_true",
                   help="Explicit override for mismatched recorded inference settings")
    b = sub.add_parser("select-best", help="Rank saved LoRA checkpoints by held-out validation WER (GPU)")
    b.add_argument("--train-run", required=True, type=Path,
                   help="Training directory containing checkpoint-N folders")
    b.add_argument("--manifest", required=True, type=Path,
                   help="Original PD validation JSONL (NOT prefixed training text)")
    b.add_argument("--audio-root", type=Path, help="Actual SAP audio root if relocated")
    b.add_argument("--out", required=True, type=Path, help="NEW PRIVATE selection output directory")
    b.add_argument("--baseline", type=Path, help="Reuse a full-coverage, config-matched zero-shot inference run")
    b.add_argument("--model-id", default=DEFAULT_MODEL)
    b.add_argument("--max-utts", type=int, default=200, help="200=selection subset; 0=full validation")
    b.add_argument("--max-duration", type=float, default=120.0,
                   help="Max evaluation clip seconds; 0=unlimited")
    b.add_argument("--max-new-tokens", type=int, default=512)
    b.add_argument("--load-in-4bit", type=int, choices=(0, 1), default=1)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--hard-fraction", type=float, default=0.25)
    b.add_argument("--metric", choices=("overall_wer", "hard_wer", "mean_speaker_wer"),
                   default="overall_wer", help="Choose selection criterion BEFORE evaluating")
    b.add_argument("--steps", type=int, nargs="+", help="Optional subset of saved checkpoint steps")
    b.add_argument("--expected-checkpoints", type=int, default=0,
                   help="Fail if actual number of saved checkpoints differs (0=skip assertion)")
    b.add_argument("--no-copy-best", dest="copy_best", action="store_false",
                   help="Do not preserve a separate copy of the winning PEFT adapter")
    b.set_defaults(copy_best=True)
    args = parser.parse_args(argv)
    if args.command == "infer":
        if args.split == "test" and not args.final:
            parser.error("Held-out test requires --final")
        if args.max_utts < 0 or args.max_duration < 0 or args.max_new_tokens <= 0:
            parser.error("Require --max-utts >= 0, --max-duration >= 0, --max-new-tokens > 0")
        if not args.manifest.is_file():
            parser.error("--manifest file not found")
    elif args.command == "compare":
        if not (0 < args.hard_fraction < 1):
            parser.error("--hard-fraction must be between 0 and 1")
    else:
        if not args.manifest.is_file() or not args.train_run.is_dir():
            parser.error("select-best requires an existing --manifest and --train-run")
        if args.max_utts < 0 or args.max_duration < 0 or args.max_new_tokens <= 0:
            parser.error("Require --max-utts >= 0, --max-duration >= 0, --max-new-tokens > 0")
        if not 0 < args.hard_fraction < 1:
            parser.error("--hard-fraction must be between 0 and 1")
        if args.expected_checkpoints < 0:
            parser.error("--expected-checkpoints must be >= 0")
        if args.steps is not None and (any(step <= 0 for step in args.steps)
                                       or len(args.steps) != len(set(args.steps))):
            parser.error("--steps requires distinct positive integer steps")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "infer":
        infer(args)
    elif args.command == "compare":
        compare(args)
    else:
        select_best(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
