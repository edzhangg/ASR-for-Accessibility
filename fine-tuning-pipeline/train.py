#!/usr/bin/env python3
"""Shared ASR LoRA trainer with safe Hugging Face checkpoint resumption.

Fresh run:
    python fine-tuning-pipeline/train.py ... --max-steps 2000 --output-dir NEW_DIR

Resume after interruption (same total training target):
    python fine-tuning-pipeline/train.py ... --max-steps 2000 \
        --output-dir EXISTING_DIR --resume-from latest

Extend an already-finished run (global step target, not *additional* steps):
    python fine-tuning-pipeline/train.py ... --max-steps 4000 \
        --output-dir EXISTING_DIR --resume-from latest

IMPORTANT:
- Extension is supported ONLY for 'constant' or 'constant_with_warmup'
  schedulers, with the original warmup configuration unchanged. A completed
  linear scheduler reaches zero LR and must not be silently extended.
- Always resume from an *actual HF checkpoint-* directory, NOT adapter-final.
- TRAIN manifests, sampling formula, seed, batch/grad-acc and LoRA settings
  must not change between runs. A resume safety contract checks these fields.
- The weighted sampler is deterministically re-seeded per epoch so that the
  Trainer's skip-first-batches mechanism uses the same recording sequence.
- This implementation targets the team's single-GPU, single-process setup;
  multi-GPU/distributed resumption is intentionally unsupported.
- Long recordings can OOM independently of whether checkpoint resume works.

Private datasets, output dirs and checkpoint state must never be committed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import re
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Mapping


BACKEND_MODULES = {"qwen": "qwen_backend"}
RESUME_CONTRACT_VERSION = 1
CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")

# These arguments alter data, model, optimizer or the sampling sequence.
# They must be identical on the new command and the original run command.
IMMUTABLE_ARGS = (
    "backend", "model_id", "sampling", "alpha", "epsilon", "max_wer",
    "seed", "lora", "lora_r", "lora_alpha", "lora_dropout",
    "audio_layers", "load_in_4bit", "gradient_checkpointing",
    "sampling_rate", "batch_size", "grad_acc", "learning_rate",
    "optimizer", "num_workers", "lr_scheduler_type", "warmup_ratio", "warmup_steps",
)


class ManifestDataset:
    """Map-style dataset; row positions match the sampler's weight positions."""

    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


def read_manifest(path: Path, *, split: str = "train") -> list[dict[str, Any]]:
    """Validate a private JSONL manifest without reading or disclosing audio."""
    rows: list[dict[str, Any]] = []
    seen_audio: set[str] = set()
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected an object")
            if not all(isinstance(row.get(k), str) and row[k].strip()
                       for k in ("audio", "text", "speaker_id", "category")):
                raise ValueError(f"{path}:{line_no}: missing audio/text/speaker_id/category")
            if row.get("split", split) != split:
                raise ValueError(f"{path}:{line_no}: expected split={split!r}")
            key = row["audio"].replace("\\", "/").casefold()
            if key in seen_audio:
                raise ValueError(f"{path}:{line_no}: duplicate audio path")
            seen_audio.add(key)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no eligible rows")
    return rows


def check_val_speaker_separation(
    train_rows: list[Mapping[str, Any]], val_manifest: Path | None
) -> None:
    if val_manifest is None:
        return
    val_speakers: set[str] = set()
    with val_manifest.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not row.get("speaker_id"):
                raise ValueError(f"{val_manifest}:{line_no}: missing speaker_id")
            val_speakers.add(str(row["speaker_id"]))
    overlap = {row["speaker_id"] for row in train_rows} & val_speakers
    if overlap:
        raise ValueError(f"Train/validation speaker overlap: {len(overlap)} speakers")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def installed_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def parse_category_probs(value: str) -> dict[str, float]:
    data = json.loads(
        value if value.lstrip().startswith("{")
        else Path(value).read_text(encoding="utf-8")
    )
    if not isinstance(data, dict) or not data:
        raise ValueError("--category-probs must contain a nonempty JSON object")
    return {str(key): float(prob) for key, prob in data.items()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=tuple(BACKEND_MODULES), default="qwen")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--speaker-wer-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--resume-from", default=None, metavar="latest|CHECKPOINT_DIR",
        help="Resume within --output-dir, using 'latest' or checkpoint-N path. "
             "Resume requires the SAME training configuration except a permitted larger --max-steps.",
    )
    parser.add_argument("--sampling", choices=("continuous", "hard_threshold"), required=True)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=0.02)
    parser.add_argument("--max-wer", type=float, default=0.30)
    parser.add_argument("--category-probs", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora", choices=("decoder_only", "encoder_decoder"), required=True)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--audio-layers", default="")
    parser.add_argument("--load-in-4bit", type=int, choices=(0, 1), default=1)
    parser.add_argument("--gradient-checkpointing", type=int, choices=(0, 1), default=1)
    parser.add_argument("--sampling-rate", type=int, default=16000)
    parser.add_argument("--max-steps", type=int, default=2,
                        help="TOTAL optimizer steps, including those already trained. Default 2 for smoke.")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-acc", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lr-scheduler-type", choices=("linear", "constant", "constant_with_warmup"),
                        default="linear", help="Use constant_with_warmup for future 2000->4000 extensions.")
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--warmup-steps", type=int, default=0,
                        help="Set a FIXED count (e.g. 60) for extendable runs; overrides warmup-ratio.")
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--optimizer", default="paged_adamw_8bit")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args(argv)

    if args.max_steps == 0 or args.max_steps < -1:
        parser.error("--max-steps must be -1 or a positive integer")
    if args.resume_from is not None and args.max_steps <= 0:
        parser.error("resume requires a positive --max-steps total")
    if any(x <= 0 for x in (args.batch_size, args.grad_acc, args.save_steps,
                            args.log_steps, args.save_total_limit, args.lora_r)):
        parser.error("batch/grad-acc/save/log/LoRA-r options must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.num_workers != 0 and args.resume_from:
        parser.error("resume currently requires --num-workers 0")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")
    if not 0 <= args.warmup_ratio < 1 or args.warmup_steps < 0:
        parser.error("invalid warmup configuration")
    if not 0 <= args.lora_dropout < 1:
        parser.error("--lora-dropout must be in [0, 1)")
    if args.lora == "decoder_only" and args.audio_layers:
        parser.error("--audio-layers only applies to encoder_decoder")
    if args.resume_from is not None and args.epochs != 1.0:
        parser.error("for resume with --max-steps, leave --epochs at its default")
    return args


def create_backend(args: argparse.Namespace):
    module = importlib.import_module(BACKEND_MODULES[args.backend])
    return module.create_backend(args)


def checkpoint_step(checkpoint: Path) -> int:
    match = CHECKPOINT_RE.fullmatch(checkpoint.name)
    if match is None:
        raise ValueError("Resume target must be a checkpoint-N folder, not adapter-final")
    return int(match.group(1))


def verify_checkpoint(checkpoint: Path) -> int:
    """Check enough files exist for a full optimizer/scheduler/RNG resume."""
    step = checkpoint_step(checkpoint)
    if not checkpoint.is_dir():
        raise ValueError("Checkpoint folder does not exist")
    required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth")
    missing = [filename for filename in required if not (checkpoint / filename).is_file()]
    if missing:
        raise ValueError(f"Checkpoint is incomplete; missing: {', '.join(missing)}")
    weight_names = (
        "adapter_model.safetensors", "adapter_model.bin", "model.safetensors", "pytorch_model.bin"
    )
    root_weights = any((checkpoint / name).is_file() for name in weight_names)
    adapter_subdir_weights = any(checkpoint.glob("*/adapter_model.safetensors")) or any(
        checkpoint.glob("*/adapter_model.bin")
    )
    if not (root_weights or adapter_subdir_weights):
        raise ValueError("Checkpoint has no adapter/model weights")
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    if int(state.get("global_step", -1)) != step:
        raise ValueError("Checkpoint folder number disagrees with trainer_state.global_step")
    return step


def select_checkpoint(run_dir: Path, resume_arg: str) -> tuple[Path, int]:
    """Resolve 'latest' or a checkpoint path, constrained to this exact run."""
    output = run_dir.resolve()
    if resume_arg == "latest":
        candidates = sorted(
            (p for p in output.glob("checkpoint-*") if CHECKPOINT_RE.fullmatch(p.name)),
            key=checkpoint_step,
            reverse=True,
        )
        if not candidates:
            raise ValueError(f"No checkpoint-N directories found in {run_dir}")
        # Do not silently roll back from an incomplete latest checkpoint.
        checkpoint = candidates[0]
    else:
        candidate = Path(resume_arg)
        if candidate.is_dir():
            checkpoint = candidate.resolve()
        elif (output / candidate).is_dir():
            checkpoint = (output / candidate).resolve()
        else:
            checkpoint = (output / candidate.name).resolve()
        if checkpoint.parent != output:
            raise ValueError("Checkpoint must be directly inside --output-dir")
    if checkpoint.parent.resolve() != output:
        raise ValueError("Checkpoint must belong to the specified run")
    return checkpoint, verify_checkpoint(checkpoint)


def _original_value(record: dict, key: str) -> Any:
    return record.get("parameters", {}).get(key)


def check_resume_contract(
    args: argparse.Namespace,
    original: dict[str, Any],
    checkpoint_step_value: int,
    *,
    train_hash: str,
    val_hash: str | None,
    wer_hash: str,
    category_probs: dict[str, float],
) -> dict[str, Any]:
    """Refuse incompatible resumed experiments before loading the GPU model."""
    if original.get("resume_contract_version") != RESUME_CONTRACT_VERSION:
        raise ValueError("This run predates the resumable sampler/metadata. Start a NEW run.")
    checks = {
        "train_manifest_sha256": train_hash,
        "val_manifest_sha256": val_hash,
        "speaker_wer_csv_sha256": wer_hash,
    }
    for key, value in checks.items():
        if original.get(key) != value:
            raise ValueError(f"Resume incompatible: {key} changed")
    if original.get("category_probs") != category_probs:
        raise ValueError("Resume incompatible: category probabilities changed")

    # Prevent silently resuming with a modified sampler, backend, or trainer.
    root = Path(__file__).parent
    for filename in ("train.py", "sampling.py", "qwen_backend.py"):
        old_hash = original.get("code_sha256", {}).get(filename)
        candidate = root / filename
        if old_hash is not None and candidate.is_file() and sha256_file(candidate) != old_hash:
            raise ValueError(f"Resume incompatible: source file {filename} changed")
    for package, old_version in original.get("packages", {}).items():
        if old_version is not None and installed_version(package) != old_version:
            raise ValueError(f"Resume incompatible: {package} version changed")

    for key in IMMUTABLE_ARGS:
        old, new = _original_value(original, key), getattr(args, key)
        if old != new:
            raise ValueError(f"Resume incompatible: --{key.replace('_', '-')} changed "
                             f"(old={old!r}, new={new!r})")
    if args.num_workers != 0:
        raise ValueError("Exact sampler replay requires --num-workers 0")
    if args.max_steps <= checkpoint_step_value:
        raise ValueError(f"--max-steps {args.max_steps} must exceed checkpoint global_step "
                         f"{checkpoint_step_value}; it is the TOTAL target, not extra steps")
    old_target = int(_original_value(original, "max_steps"))
    if args.max_steps < old_target:
        raise ValueError("Resume must not reduce the original total step target")
    extending = args.max_steps > old_target
    if extending:
        if args.lr_scheduler_type not in ("constant", "constant_with_warmup"):
            raise ValueError(
                "Cannot extend a finished LINEAR schedule: learning rate decayed to zero. "
                "Start a new run with --lr-scheduler-type constant_with_warmup "
                "--warmup-steps 60 to allow future extensions."
            )
        if args.lr_scheduler_type == "constant_with_warmup" and args.warmup_steps <= 0:
            raise ValueError(
                "Extending constant_with_warmup requires a FIXED --warmup-steps "
                "from the initial run, not a ratio that changes with max_steps"
            )
    return {"extending": extending, "initial_max_steps": old_target,
            "resume_step": checkpoint_step_value, "new_max_steps": args.max_steps}


def build_epoch_seeded_sampler(base_sampler, seed: int):
    """Wrap sampling.py's distribution with deterministic per-epoch draws.

    HF Trainer/Accelerate calls `set_epoch(epoch)` on the dataloader sampler.
    Restoring epoch e and skipping the first K batches will then produce the
    same K+1'th recording as an uninterrupted run, regardless of earlier epochs.
    """
    import torch

    class EpochSeededWeightedSampler(torch.utils.data.WeightedRandomSampler):
        def __init__(self):
            super().__init__(
                weights=base_sampler.weights,
                num_samples=base_sampler.num_samples,
                replacement=base_sampler.replacement,
                generator=torch.Generator(),
            )
            self.base_seed = seed
            self.epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self.epoch = int(epoch)

        def __iter__(self):
            self.generator.manual_seed(self.base_seed + self.epoch)
            yield from super().__iter__()

    return EpochSeededWeightedSampler()


def make_training_record(
    args: argparse.Namespace,
    backend,
    train_rows: list[dict],
    category_probs: dict[str, float],
    train_hash: str,
    val_hash: str | None,
    wer_hash: str,
) -> dict[str, Any]:
    path_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    source_dir = Path(__file__).parent
    return {
        "resume_contract_version": RESUME_CONTRACT_VERSION,
        "backend": args.backend, "model_id": backend.model_id,
        "sampling": args.sampling, "lora": args.lora,
        "parameters": path_dict,
        "train_records": len(train_rows),
        "train_speakers": len({row["speaker_id"] for row in train_rows}),
        "train_manifest_sha256": train_hash,
        "val_manifest_sha256": val_hash,
        "speaker_wer_csv_sha256": wer_hash,
        "category_probs": category_probs,
        "backend_info": backend.info,
        "packages": {name: installed_version(name) for name in (
            "torch", "transformers", "accelerate", "qwen-asr", "peft", "bitsandbytes"
        )},
        "code_sha256": {name: sha256_file(source_dir / name) for name in (
            "train.py", "sampling.py", "qwen_backend.py"
        ) if (source_dir / name).is_file()},
        "sampler": "epoch_seeded_weighted_random_sampler_v1",
        "warning": "PRIVATE: training paths, checkpoints and model adapters; do not commit.",
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    for path in (args.train_manifest, args.val_manifest, args.speaker_wer_csv):
        if path is not None and not path.is_file():
            raise SystemExit(f"Missing input file: {path}")
    if args.resume_from is None:
        if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
            raise SystemExit("Fresh training requires an empty/new --output-dir. "
                             "Use --resume-from latest for an existing run.")
    else:
        if not (args.output_dir / "training_config.json").is_file():
            raise SystemExit("Resume requires the original run's training_config.json")

    from sampling import build_sampler, load_speaker_wer_csv
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for QLoRA training")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_world_size() != 1:
            raise SystemExit("Distributed training/resume is not supported by this pipeline")
    if int(__import__("os").environ.get("WORLD_SIZE", "1")) != 1:
        raise SystemExit("Only single-process GPU training is supported")

    train_rows = read_manifest(args.train_manifest)
    check_val_speaker_separation(train_rows, args.val_manifest)
    speaker_wer = load_speaker_wer_csv(args.speaker_wer_csv)
    category_probs = parse_category_probs(args.category_probs)
    train_hash = sha256_file(args.train_manifest)
    val_hash = sha256_file(args.val_manifest) if args.val_manifest else None
    wer_hash = sha256_file(args.speaker_wer_csv)

    checkpoint = None
    resume_info = None
    original = None
    if args.resume_from is not None:
        original = json.loads((args.output_dir / "training_config.json").read_text(encoding="utf-8"))
        try:
            checkpoint, step = select_checkpoint(args.output_dir, args.resume_from)
            resume_info = check_resume_contract(
                args, original, step, train_hash=train_hash,
                val_hash=val_hash, wer_hash=wer_hash, category_probs=category_probs
            )
        except ValueError as exc:
            raise SystemExit(f"RESUME REFUSED: {exc}") from exc
        print(f"Resume: {checkpoint.name} (global step {step} -> total {args.max_steps})")
        if resume_info["extending"]:
            print("Extension: original LR schedule is constant after warmup; optimizer/scheduler will be restored.")

    set_seed(args.seed)
    base_sampler = build_sampler(
        train_rows, speaker_wer,
        strategy=args.sampling, seed=args.seed,
        alpha=args.alpha, epsilon=args.epsilon, max_wer=args.max_wer,
        category_probs=category_probs, num_samples=len(train_rows),
    )
    sampler = build_epoch_seeded_sampler(base_sampler, args.seed)
    dataset = ManifestDataset(train_rows)

    backend = create_backend(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint is None:
        record = make_training_record(
            args, backend, train_rows, category_probs,
            train_hash, val_hash, wer_hash,
        )
        (args.output_dir / "training_config.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    else:
        if backend.model_id != original.get("model_id"):
            raise SystemExit("RESUME REFUSED: resolved model ID has changed")
        if backend.info.get("lora") != original.get("backend_info", {}).get("lora"):
            raise SystemExit("RESUME REFUSED: LoRA target architecture changed")
        # Keep original config immutable. Record each continuation separately.
        event = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **resume_info,
                 "checkpoint": checkpoint.name}
        with (args.output_dir / "resume_history.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(event) + "\n")

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_acc,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        num_train_epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_steps=args.log_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_only_model=False,  # MUST include optimizer/scheduler/RNG for resume.
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        dataloader_drop_last=True,  # stable num_update_steps_per_epoch, avoid final short-batch ambiguity
        gradient_checkpointing=bool(args.gradient_checkpointing),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=backend.compute_dtype == torch.bfloat16,
        fp16=backend.compute_dtype == torch.float16,
        optim=args.optimizer,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        ignore_data_skip=False,
        eval_strategy="no",
    )

    class WeightedASRTrainer(Trainer):
        """Trainer with weighted per-epoch replay and gradient sanity gate."""

        _did_check_gradients = False

        def _get_train_sampler(self, *a, **kw):
            return sampler

        def _prepare_inputs(self, inputs):
            inputs = super()._prepare_inputs(inputs)
            for key, value in inputs.items():
                if torch.is_tensor(value) and value.is_floating_point():
                    inputs[key] = value.to(dtype=backend.compute_dtype)
            return inputs

        def training_step(self, model, inputs, *a, **kw):
            loss = super().training_step(model, inputs, *a, **kw)
            if not self._did_check_gradients:
                report = backend.check_first_gradients(model, args.lora)
                report_name = ("gradient_check.json" if checkpoint is None
                               else f"gradient_check_resume_{checkpoint.name}.json")
                (args.output_dir / report_name).write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8"
                )
                self._did_check_gradients = True
            return loss

    trainer = WeightedASRTrainer(
        model=backend.model,
        args=training_args,
        train_dataset=dataset,
        data_collator=backend.collate,
        processing_class=backend.processor,
    )
    trainer.model_accepts_loss_kwargs = False
    # Runtime check catches unexpected changes in Transformers/Accelerate.
    prepared_loader = trainer.get_train_dataloader()
    if not hasattr(prepared_loader, "set_epoch"):
        raise RuntimeError("Accelerate dataloader lacks set_epoch; sampler replay is unsafe")
    prepared_loader.set_epoch(0)
    if sampler.epoch != 0:
        raise RuntimeError("The prepared dataloader does not forward set_epoch to sampler")
    prepared_loader.set_epoch(1)
    if sampler.epoch != 1:
        raise RuntimeError("The prepared dataloader does not forward set_epoch to sampler")
    sampler.set_epoch(0)

    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)

    adapter_dir = args.output_dir / "adapter-final"
    trainer.save_model(str(adapter_dir))
    backend.save_processor(adapter_dir)
    (args.output_dir / "gpu_usage.json").write_text(json.dumps({
        "peak_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
    }, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "log_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Training complete: global_step={trainer.state.global_step} / target={args.max_steps}")
    print(f"Private adapter saved to: {adapter_dir}")
    print("Run evaluate.py separately for held-out WER/CER.")


if __name__ == "__main__":
    main()
