#!/usr/bin/env python3
"""Read-only EP06 text and speaker evaluation for the accepted v0.4 prediction."""
from __future__ import annotations

import argparse
import difflib
import re
import unicodedata
from pathlib import Path
from typing import Any


TIMESTAMP_RE = re.compile(r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2})\.(?P<ms>\d{3})")
VOICE_RE = re.compile(r"<v\s+([^>]+)>", re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")
SPEAKER_ID_RE = re.compile(r"(?:S[0-9]{2}|S_UNKNOWN)")
QIN_YUE = "\u79e6\u8d8a"
JIANG_XIAOAI = "\u6c5f\u7b71\u7231"
JIANG_XIAOAI_VARIANT = "\u6c5f\u7b71\u611b"


def timestamp_ms(value: str) -> int:
    match = TIMESTAMP_RE.search(value.strip())
    if not match:
        raise ValueError(f"Invalid WebVTT timestamp: {value!r}")
    return (
        int(match["h"]) * 3_600_000
        + int(match["m"]) * 60_000
        + int(match["s"]) * 1_000
        + int(match["ms"])
    )


def parse_vtt(path: Path) -> list[dict[str, Any]]:
    cues = []
    contents = path.read_text(encoding="utf-8-sig")
    for block in re.split(r"\n\s*\n", contents):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        time_index = next(
            (index for index, line in enumerate(lines) if "-->" in line),
            None,
        )
        if time_index is None or time_index + 1 >= len(lines):
            continue

        start_text, end_text = lines[time_index].split("-->", 1)
        start_ms = timestamp_ms(start_text)
        end_ms = timestamp_ms(end_text)
        if end_ms <= start_ms:
            continue

        body = " ".join(lines[time_index + 1 :])
        voice = VOICE_RE.search(body)
        speaker = voice.group(1).strip() if voice else None
        text = unicodedata.normalize("NFC", TAG_RE.sub("", body))
        text = re.sub(r"\s+", "", text)
        cues.append(
            {
                "start_ms": start_ms,
                "end_ms": end_ms,
                "speaker": speaker,
                "text": text,
            }
        )
    return cues


def levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, 1):
        current = [left_index]
        for right_index, right_char in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def role_for(label: str) -> str:
    if label == QIN_YUE:
        return "Qin Yue"
    if label in {JIANG_XIAOAI, JIANG_XIAOAI_VARIANT}:
        return "Jiang Xiaoai"
    return "support"


def main() -> int:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction",
        type=Path,
        default=project_root / "runs" / "v0.4-ep01-05" / "EP06_pred.vtt",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=project_root / "input" / "橙橙小爱" / "EP06_accurate.zh.vtt",
    )
    args = parser.parse_args()

    predicted = parse_vtt(args.prediction)
    reference = parse_vtt(args.reference)
    predicted_text = "".join(cue["text"] for cue in predicted)
    reference_text = "".join(cue["text"] for cue in reference)
    if not reference_text:
        raise ValueError("Reference VTT contains no text")

    distance = levenshtein(predicted_text, reference_text)
    similarity = difflib.SequenceMatcher(
        None, predicted_text, reference_text, autojunk=False
    ).ratio()
    print(f"Text chars (pred/reference): {len(predicted_text)}/{len(reference_text)}")
    print(
        f"CER: {distance}/{len(reference_text)} = "
        f"{distance / len(reference_text):.2%}"
    )
    print(f"SequenceMatcher similarity: {similarity:.2%}")

    predicted_dialogue = [cue for cue in predicted if cue["speaker"]]
    reference_dialogue = [cue for cue in reference if cue["speaker"]]
    print(
        "Dialogue cues (pred/reference): "
        f"{len(predicted_dialogue)}/{len(reference_dialogue)}"
    )

    matched = []
    for cue in predicted_dialogue:
        overlapping = []
        for reference_cue in reference_dialogue:
            overlap = max(
                0,
                min(cue["end_ms"], reference_cue["end_ms"])
                - max(cue["start_ms"], reference_cue["start_ms"]),
            )
            if overlap:
                overlapping.append((overlap, reference_cue))
        if overlapping:
            overlap, reference_cue = max(
                overlapping,
                key=lambda item: (
                    item[0],
                    -abs(cue["start_ms"] - item[1]["start_ms"]),
                ),
            )
            matched.append((cue, reference_cue, overlap))

    id_roles: dict[str, str] = {}
    for cue, reference_cue, _ in matched:
        id_roles.setdefault(cue["speaker"], role_for(reference_cue["speaker"]))

    correct = sum(
        id_roles[cue["speaker"]] == role_for(reference_cue["speaker"])
        for cue, reference_cue, _ in matched
    )
    total = len(predicted_dialogue)
    matched_count = len(matched)
    strict_id_count = sum(
        bool(SPEAKER_ID_RE.fullmatch(cue["speaker"]))
        for cue in predicted_dialogue
    )
    print(
        f"Dialogue cues with temporal reference match: "
        f"{matched_count}/{total}"
    )
    print(
        f"Speaker attribution (IDs anchored to first matched cue): "
        f"{correct}/{total} = {correct / total:.2%}" if total else "No predicted dialogue cues"
    )
    print(
        f"Speaker attribution among matched cues: "
        f"{correct}/{matched_count} = {correct / matched_count:.2%}"
        if matched_count
        else "Speaker attribution among matched cues: n/a"
    )
    print(f"Strict speaker-ID format: {strict_id_count}/{total}")
    print(f"First-match ID roles: {id_roles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
