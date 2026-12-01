#!/usr/bin/env python3
"""Validate the multimodal manifest before any Colab training run.

This validates the data contract only. It does not claim that the model has
learned video/audio understanding yet.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any


TIME_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2})\.(\d{3})$")
SPEAKER_ID_RE = re.compile(r"(?:S\d{2}|S_UNKNOWN)")
ALLOWED_MODES = {"oral", "monologue", "telepathy", "unknown"}
ALLOWED_TEXT_KINDS = {"sub", "cap", "ignore"}


def normalize_speaker_label(label: str) -> str:
    return " ".join(unicodedata.normalize("NFC", label).split()).casefold()


def source_speaker_labels(row: dict[str, Any]) -> list[str]:
    labels = []
    seen = set()
    for cue in row.get("source_cues", []):
        for segment in cue.get("segments", []):
            label = segment.get("speaker_label")
            if label:
                normalized = normalize_speaker_label(label)
                if normalized not in seen:
                    labels.append(label)
                    seen.add(normalized)
    return labels


def seconds(value: str) -> float:
    match = TIME_RE.fullmatch(value)
    if not match:
        raise ValueError(f"invalid timestamp: {value!r}")
    hours, minutes, secs, millis = (int(part) for part in match.groups())
    return hours * 3600 + minutes * 60 + secs + millis / 1000


def parse_target(target: str, duration: float) -> dict[str, int]:
    counts = {"SPK": 0, "UTT": 0, "TXT": 0}
    declared_speakers: set[str] = set()
    semantic_valid = True
    seen_utterance = False
    for line_number, line in enumerate(target.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("|", 6)
        kind = fields[0]
        if kind == "SPK":
            if (
                len(fields) != 4
                or not SPEAKER_ID_RE.fullmatch(fields[1])
                or not fields[2].strip()
                or not fields[3].strip()
                or fields[2].strip().casefold() == "unknown"
                or fields[3].strip().casefold() == "unknown"
            ):
                raise ValueError(f"bad SPK line {line_number}: {line!r}")
            if seen_utterance:
                semantic_valid = False
            declared_speakers.add(fields[1])
            counts["SPK"] += 1
        elif kind == "UTT":
            if len(fields) != 7:
                raise ValueError(f"bad UTT line {line_number}: {line!r}")
            start, end = seconds(fields[1]), seconds(fields[2])
            if not (0 <= start < end <= duration + 0.25):
                raise ValueError(f"UTT timestamp out of range: {line!r}")
            if not SPEAKER_ID_RE.fullmatch(fields[3]):
                raise ValueError(f"bad speaker id: {line!r}")
            if fields[4] not in ALLOWED_MODES:
                semantic_valid = False
            if fields[3] != "S_UNKNOWN" and fields[3] not in declared_speakers:
                semantic_valid = False
            counts["UTT"] += 1
            seen_utterance = True
        elif kind == "TXT":
            if len(fields) != 5:
                raise ValueError(f"bad TXT line {line_number}: {line!r}")
            start, end = seconds(fields[1]), seconds(fields[2])
            if not (0 <= start < end <= duration + 0.25):
                raise ValueError(f"TXT timestamp out of range: {line!r}")
            if fields[3] not in ALLOWED_TEXT_KINDS:
                raise ValueError(f"bad TXT kind: {line!r}")
            counts["TXT"] += 1
        else:
            raise ValueError(f"unknown target record {kind!r} at line {line_number}")

    if counts["UTT"] == 0 or counts["TXT"] == 0:
        raise ValueError("sample must contain at least one UTT and one TXT")
    if not semantic_valid:
        raise ValueError("semantic schema invalid: speaker/mode/SPK ordering")
    return counts


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    root = Path(__file__).resolve().parent
    config = json.loads((root / "prepare_config.json").read_text(encoding="utf-8"))
    dataset_dir = root / config["output_dir"]
    profiles_path = root / config["speaker_profiles_path"]
    raw_profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
    profiles = {
        normalize_speaker_label(label): profile
        for label, profile in raw_profiles.items()
    }
    report: dict[str, Any] = {"status": "ok", "splits": {}, "errors": []}
    profile_stats = {
        "labels_seen": set(),
        "labels_mapped": set(),
        "mapped_spk_records": 0,
        "fallback_spk_records": 0,
    }

    for split in ("train", "validation", "test"):
        path = dataset_dir / f"{split}_multimodal.jsonl"
        rows = load_rows(path)
        split_report = {
            "samples": len(rows),
            "semantic_schema_valid_samples": 0,
            "utt": 0,
            "txt": 0,
            "spk": 0,
            "labeled_utt": 0,
            "profiled_spk": 0,
            "fallback_spk": 0,
        }
        for row in rows:
            try:
                for media_key in ("video_path", "audio_path"):
                    media_path = dataset_dir / row[media_key]
                    if config.get("extract_media", True) and not media_path.exists():
                        raise ValueError(f"missing media: {row[media_key]}")
                counts = parse_target(row["target"], float(row["duration_sec"]))
                split_report["utt"] += counts["UTT"]
                split_report["txt"] += counts["TXT"]
                split_report["spk"] += counts["SPK"]
                labels = source_speaker_labels(row)
                spk_records = [
                    line.split("|", 3)
                    for line in row["target"].splitlines()
                    if line.startswith("SPK|")
                ]
                if len(labels) != len(spk_records):
                    raise ValueError(
                        f"source speaker/SPK row count mismatch: {len(labels)} != {len(spk_records)}"
                    )
                for label, record in zip(labels, spk_records):
                    normalized = normalize_speaker_label(label)
                    profile_stats["labels_seen"].add(normalized)
                    profile = profiles.get(normalized)
                    if profile:
                        if record[2] != profile.get("visual_desc") or record[3] != profile.get("vocal_desc"):
                            raise ValueError(f"SPK profile differs from profile table for {label!r}")
                        profile_stats["labels_mapped"].add(normalized)
                        profile_stats["mapped_spk_records"] += 1
                        split_report["profiled_spk"] += 1
                    else:
                        profile_stats["fallback_spk_records"] += 1
                        split_report["fallback_spk"] += 1
                split_report["semantic_schema_valid_samples"] += 1
                split_report["labeled_utt"] += sum(
                    1 for line in row["target"].splitlines()
                    if line.startswith("UTT|") and "|S_UNKNOWN|" not in line
                )
            except (KeyError, TypeError, ValueError) as exc:
                report["errors"].append({"split": split, "id": row.get("id"), "error": str(exc)})
        report["splits"][split] = split_report

    unmapped_labels = sorted(
        profile_stats["labels_seen"] - profile_stats["labels_mapped"]
    )
    report["speaker_profile_coverage"] = {
        "unique_source_labels": len(profile_stats["labels_seen"]),
        "mapped_source_labels": len(profile_stats["labels_mapped"]),
        "unmapped_source_labels": unmapped_labels,
        "mapped_spk_records_with_matching_descriptions": profile_stats["mapped_spk_records"],
        "neutral_fallback_spk_records": profile_stats["fallback_spk_records"],
        "mapped_description_rate": (
            1.0
            if profile_stats["mapped_spk_records"] + profile_stats["fallback_spk_records"] == 0
            else profile_stats["mapped_spk_records"]
            / (profile_stats["mapped_spk_records"] + profile_stats["fallback_spk_records"])
        ),
    }

    train_episodes = set(config.get("train_episodes", []))
    test_episodes = set(config.get("test_episodes", []))
    for split in ("train", "validation"):
        for row in load_rows(dataset_dir / f"{split}_multimodal.jsonl"):
            if row.get("episode") not in train_episodes:
                report["errors"].append({
                    "split": split,
                    "id": row.get("id"),
                    "error": "non-training episode found in train/validation split",
                })
    test_rows = load_rows(dataset_dir / "test_multimodal.jsonl")
    if any(row.get("episode") not in test_episodes for row in test_rows):
        report["errors"].append({
            "split": "test",
            "id": None,
            "error": "test split contains an episode outside test_episodes",
        })
    test_starts = [float(row["chunk_start_sec"]) for row in test_rows]
    if test_starts != sorted(test_starts):
        report["errors"].append({
            "split": "test",
            "id": None,
            "error": "test chunks are not in chronological order",
        })

    if report["errors"]:
        report["status"] = "failed"
    else:
        train_rows = load_rows(dataset_dir / "train_multimodal.jsonl")
        overfit_rows = train_rows[:16]
        overfit_path = dataset_dir / "phase_b_overfit16.jsonl"
        overfit_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in overfit_rows),
            encoding="utf-8",
        )
        report["phase_b_overfit_file"] = overfit_path.relative_to(root).as_posix()
        report["phase_b_overfit_samples"] = len(overfit_rows)

    report_path = dataset_dir / "validation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
