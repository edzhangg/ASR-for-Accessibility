#!/usr/bin/env python3
"""Shared speaker-first sampling for Parkinson's ASR fine-tuning.

Both strategies use the SAME hierarchy and category policy:

    Category -> Speaker -> Recording

1. Choose category c with probability q[c].
2. Choose a speaker s among speakers with eligible recordings in c.
   - continuous: probability proportional to a smoothed, capped WER weight.
   - hard_threshold: choose hard/other with 50%/50%, then a speaker
     uniformly within the selected group and category.
3. Choose uniformly among the eligible recordings for (s, c).

The three-stage procedure is represented by ONE per-recording probability
vector, which is compatible with torch.utils.data.WeightedRandomSampler.
The returned vector is aligned exactly with the input train_rows order.

Only TRAIN speaker zero-shot WER is used. This module never reads audio,
modifies manifests, or accesses validation/test speaker difficulty.

Requirements for hard_threshold:
    * Hard speakers are the top ceil(hard_fraction * S) TRAIN speakers by WER.
    * Every configured category must have both hard and other speakers.
      Otherwise the requested category quotas AND 50/50 conditional group
      proportions are infeasible, so we raise instead of silently relaxing.

The public API (load_speaker_wer_csv, calculate_probabilities, build_sampler)
remains compatible with the current fine-tuning-pipeline/train.py.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence


DEFAULT_HARD_FRACTION = 0.25
DEFAULT_HARD_MASS = 0.50


def load_speaker_wer_csv(path: str | Path) -> dict[str, float]:
    """Load TRAIN speaker WER as fractions, not percent values.

    Required CSV columns: speaker_id, difficulty_wer_percent.
    A CSV value of 15.0 becomes 0.15. A WER above 100% is valid in ASR
    (for example, due to insertions), so we do not cap values on load.

    The caller must ensure this file came from TRAIN zero-shot evaluation.
    """
    result: dict[str, float] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {
            "speaker_id", "difficulty_wer_percent"
        }.issubset(reader.fieldnames):
            raise ValueError("WER CSV needs speaker_id and difficulty_wer_percent columns")

        for line_no, row in enumerate(reader, start=2):
            speaker = (row.get("speaker_id") or "").strip()
            if not speaker or speaker in result:
                raise ValueError(f"Empty or duplicated speaker ID on WER CSV line {line_no}")
            try:
                wer = float(row["difficulty_wer_percent"]) / 100.0
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid WER on CSV line {line_no}") from exc
            if not math.isfinite(wer) or wer < 0:
                raise ValueError(f"Invalid WER on CSV line {line_no}")
            result[speaker] = wer

    if not result:
        raise ValueError("Speaker WER CSV is empty")
    return result


def _validate_and_group(
    train_rows: Sequence[Mapping],
    speaker_wer: Mapping[str, float],
    category_probs: Mapping[str, float] | None,
) -> tuple[
    dict[str, float],
    list[tuple[str, str]],
    dict[str, set[str]],
    Counter[tuple[str, str]],
]:
    """Validate TRAIN-only metadata and count recordings per (category, speaker)."""
    if not train_rows:
        raise ValueError("Training manifest is empty")
    if category_probs is None:
        raise ValueError("category_probs is required for category-first sampling")

    try:
        shares = {str(name): float(value) for name, value in category_probs.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid category probability mapping") from exc
    if not shares or any(
        not name.strip() or not math.isfinite(value) or value <= 0
        for name, value in shares.items()
    ):
        raise ValueError("Every configured category needs a positive finite probability")
    if not math.isclose(math.fsum(shares.values()), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Category probabilities must sum to 1")

    pairs: list[tuple[str, str]] = []
    by_category: dict[str, set[str]] = defaultdict(set)
    counts: Counter[tuple[str, str]] = Counter()
    missing_wer_rows = 0

    for row_index, row in enumerate(train_rows):
        if row.get("split", "train") != "train":
            raise ValueError(f"Sampling accepts TRAIN rows only (row {row_index})")
        speaker, category = row.get("speaker_id"), row.get("category")
        if not isinstance(speaker, str) or not speaker.strip():
            raise ValueError(f"Missing speaker_id at training row {row_index}")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Missing category at training row {row_index}")
        speaker, category = speaker.strip(), category.strip()
        pairs.append((category, speaker))
        by_category[category].add(speaker)
        counts[(category, speaker)] += 1
        if speaker not in speaker_wer:
            missing_wer_rows += 1

    if set(by_category) != set(shares):
        raise ValueError(
            "TRAIN categories and category_probs differ. Explicitly filter/handle "
            "unconfigured training categories during data preparation"
        )
    if missing_wer_rows:
        raise ValueError(
            f"TRAIN speaker WER missing for {missing_wer_rows} recording rows"
        )
    for speaker in set().union(*by_category.values()):
        try:
            wer = float(speaker_wer[speaker])
        except (TypeError, ValueError) as exc:
            raise ValueError("Non-numeric TRAIN speaker WER") from exc
        if not math.isfinite(wer) or wer < 0:
            raise ValueError("TRAIN speaker WER must be finite and nonnegative")

    return shares, pairs, by_category, counts


def _hard_speaker_set(
    speakers: set[str],
    speaker_wer: Mapping[str, float],
    hard_fraction: float,
) -> set[str]:
    """Hardest fraction of *retained TRAIN speakers*, with deterministic ties."""
    if not math.isfinite(hard_fraction) or not 0 < hard_fraction < 1:
        raise ValueError("hard_fraction must be strictly between 0 and 1")
    n_hard = math.ceil(len(speakers) * hard_fraction)
    if n_hard == len(speakers):
        raise ValueError("Not enough speakers for both hard and other groups")
    ranking = sorted(speakers, key=lambda s: (-float(speaker_wer[s]), s))
    return set(ranking[:n_hard])


def calculate_probabilities(
    train_rows: Sequence[Mapping],
    speaker_wer: Mapping[str, float],
    *,
    strategy: str = "continuous",
    alpha: float = 1.0,
    epsilon: float = 0.02,
    max_wer: float = 0.30,
    category_probs: Mapping[str, float] | None = None,
    hard_fraction: float = DEFAULT_HARD_FRACTION,
    hard_mass: float = DEFAULT_HARD_MASS,
) -> list[float]:
    """Return one probability per TRAIN recording, in unchanged manifest order.

    Continuous:
        w_s = (epsilon + min(WER_s, max_wer)) ** alpha
        P(i) = q_c * [w_s / sum_{s' in S_c}(w_s')] / n_(s,c)

    Hard threshold:
        G = top ceil(hard_fraction * S) training speakers by WER
        P(i) = q_c * [hard_mass / |G_c|] / n_(s,c), if s is hard
             = q_c * [(1 - hard_mass) / |O_c|] / n_(s,c), otherwise

    S_c: speakers with at least one eligible recording in category c.
    G_c/O_c: hard/other speakers with recordings in category c.
    n_(s,c): eligible recording count for speaker s in category c.

    Both approaches: category first, speaker second, recording uniformly last.
    All final probability sums/constraints are checked, not merely assumed.
    """
    shares, pairs, by_category, counts = _validate_and_group(
        train_rows, speaker_wer, category_probs
    )

    # Conditional P(speaker | category). It must NOT scale with the number of
    # recordings owned by that speaker.
    speaker_given_category: dict[tuple[str, str], float] = {}

    if strategy == "continuous":
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and >= 0")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and > 0")
        if not math.isfinite(max_wer) or max_wer <= 0:
            raise ValueError("max_wer must be finite and > 0")

        for category, speakers in by_category.items():
            weights = {
                speaker: (epsilon + min(float(speaker_wer[speaker]), max_wer)) ** alpha
                for speaker in speakers
            }
            total = math.fsum(weights[speaker] for speaker in sorted(speakers))
            if not math.isfinite(total) or total <= 0:
                raise ValueError("Continuous speaker weights are not finite/positive")
            for speaker in speakers:
                speaker_given_category[(category, speaker)] = weights[speaker] / total

    elif strategy == "hard_threshold":
        if not math.isfinite(hard_mass) or not 0 < hard_mass < 1:
            raise ValueError("hard_mass must be strictly between 0 and 1")
        all_speakers = set().union(*by_category.values())
        hard = _hard_speaker_set(all_speakers, speaker_wer, hard_fraction)

        for category, speakers in by_category.items():
            hard_here = speakers & hard
            other_here = speakers - hard
            if not hard_here or not other_here:
                raise ValueError(
                    "Cannot enforce both category shares and hard/other mass: "
                    f"category {category!r} has an empty hard or other speaker group. "
                    "Check retained training speaker/category coverage."
                )
            for speaker in hard_here:
                speaker_given_category[(category, speaker)] = hard_mass / len(hard_here)
            for speaker in other_here:
                speaker_given_category[(category, speaker)] = (1 - hard_mass) / len(other_here)
    else:
        raise ValueError("strategy must be 'continuous' or 'hard_threshold'")

    # Last stage: uniform recording conditional on its (speaker, category).
    probabilities = [
        shares[category] * speaker_given_category[(category, speaker)]
        / counts[(category, speaker)]
        for category, speaker in pairs
    ]

    if any(not math.isfinite(p) or p <= 0 for p in probabilities):
        raise ValueError("Every eligible recording must have positive finite probability")
    if not math.isclose(math.fsum(probabilities), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Final sampling probabilities must sum to one")

    # Assert final (not intermediate) category marginals for both strategies.
    category_masses: dict[str, float] = defaultdict(float)
    for (category, _), probability in zip(pairs, probabilities):
        category_masses[category] += probability
    for category, target in shares.items():
        if not math.isclose(category_masses[category], target, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Final category probability constraint is violated")

    if strategy == "hard_threshold":
        actual_hard_mass = math.fsum(
            p for (_, speaker), p in zip(pairs, probabilities) if speaker in hard
        )
        if not math.isclose(actual_hard_mass, hard_mass, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Final hard/other probability constraint is violated")

    return probabilities


def build_sampler(
    train_rows: Sequence[Mapping],
    speaker_wer: Mapping[str, float],
    *,
    strategy: str = "continuous",
    seed: int = 42,
    alpha: float = 1.0,
    epsilon: float = 0.02,
    max_wer: float = 0.30,
    category_probs: Mapping[str, float] | None = None,
    num_samples: int | None = None,
    hard_fraction: float = DEFAULT_HARD_FRACTION,
    hard_mass: float = DEFAULT_HARD_MASS,
):
    """Build the shared PyTorch sampler without changing train.py.

    Draws WITH replacement. Default draw count is len(train_rows).
    The row order must be identical in this function and the Trainer Dataset.
    A seeded generator makes fresh runs deterministic; exact checkpoint
    resumption additionally needs sampler RNG-state checkpointing in train.py.
    """
    import torch
    from torch.utils.data import WeightedRandomSampler

    probabilities = calculate_probabilities(
        train_rows,
        speaker_wer,
        strategy=strategy,
        alpha=alpha,
        epsilon=epsilon,
        max_wer=max_wer,
        category_probs=category_probs,
        hard_fraction=hard_fraction,
        hard_mass=hard_mass,
    )
    draws = len(train_rows) if num_samples is None else num_samples
    if type(draws) is not int or draws <= 0:
        raise ValueError("num_samples must be a positive integer")

    return WeightedRandomSampler(
        weights=torch.tensor(probabilities, dtype=torch.double),
        num_samples=draws,
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
