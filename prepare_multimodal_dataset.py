#!/usr/bin/env python3
"""Build aligned video/audio chunks with speaker labels from Chinese VTT cues.

The VTT files use WebVTT voice tags such as ``<v 秦越>...``. These labels are
preserved as stable speaker IDs in the target text. Speech mode, pitch and OCR
regions are still not annotated, so this remains a preparation phase rather
than the final multimodal training job.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
from pathlib import Path
from typing import Any


TIME_RE = re.compile(
    r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2})\.(?P<ms>\d{3})"
)
VOICE_RE = re.compile(r"<v\s+([^>]+)>", re.IGNORECASE)
VOICE_TAG_RE = re.compile(r"<v\b[^>]*>", re.IGNORECASE)
VOICE_PREFIX_RE = re.compile(r"<v\b", re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")


def is_screen_card(text: str) -> bool:
    """Recognize both 《...》 and the full-width 〈...〉 cards in the labels."""
    stripped = text.strip()
    return (stripped.startswith("《") and "》" in stripped) or (
        stripped.startswith("〈") and "〉" in stripped
    )


def parse_time(value: str) -> float:
    match = TIME_RE.search(value.strip())
    if not match:
        raise ValueError(f"Invalid VTT timestamp: {value!r}")
    return (
        int(match["h"]) * 3600
        + int(match["m"]) * 60
        + int(match["s"])
        + int(match["ms"]) / 1000
    )


def format_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total_ms = int(round(seconds * 1000))
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def clean_text(value: str) -> str:
    return TAG_RE.sub("", value).replace("\r", " ").replace("\n", " ").strip()


def parse_voice_segments(body: str) -> list[dict[str, str | None]]:
    matches = list(VOICE_RE.finditer(body))
    if not matches:
        if VOICE_PREFIX_RE.search(body):
            raise ValueError(f"Malformed or empty WebVTT voice tag: {body!r}")
        text = clean_text(body)
        return [{"speaker_label": None, "text": text}] if text else []

    segments: list[dict[str, str | None]] = []
    for index, match in enumerate(matches):
        next_start = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        text = clean_text(body[match.end():next_start])
        if text:
            segments.append({
                "speaker_label": match.group(1).strip(),
                "text": text,
            })
    return segments


def read_vtt(path: Path) -> list[dict[str, Any]]:
    blocks = re.split(r"\n\s*\n", path.read_text(
        encoding="utf-8-sig"
    ))
    cues: list[dict[str, Any]] = []

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        time_index = next(
            (i for i, line in enumerate(lines) if "-->" in line),
            None,
        )
        if time_index is None:
            continue

        start_text, end_text = lines[time_index].split("-->", 1)
        settings = end_text.strip()
        line_setting = next(
            (token for token in settings.split() if token.startswith("line:")),
            None,
        )
        body = " ".join(lines[time_index + 1:]).strip()
        if not body:
            continue

        start = parse_time(start_text)
        end = parse_time(end_text)
        if end <= start:
            continue

        cues.append({
            "start": start,
            "end": end,
            "line_setting": line_setting,
            "text": clean_text(body),
            "segments": parse_voice_segments(body),
        })

    return cues


def episode_id(path: Path) -> str | None:
    match = re.search(r"EP\d+", path.name, re.IGNORECASE)
    return match.group(0).upper() if match else None


def find_file(root: Path, episode: str, suffix: str) -> Path:
    candidates = sorted(
        path for path in root.glob(f"*{episode}*{suffix}")
        if path.is_file()
    )
    if not candidates:
        raise FileNotFoundError(
            f"Cannot find {episode} file ending with {suffix} in {root}"
        )
    return candidates[0]


def group_cues(
    cues: list[dict[str, Any]],
    max_chunk_sec: float,
    min_chunk_sec: float,
) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []

    for cue in cues:
        if not current:
            current = [cue]
            continue

        proposed_end = cue["end"]
        current_start = current[0]["start"]
        current_duration = proposed_end - current_start

        if current_duration <= max_chunk_sec:
            current.append(cue)
            continue

        if current[-1]["end"] - current_start < min_chunk_sec:
            current.append(cue)
        else:
            groups.append(current)
            current = [cue]

    if current:
        groups.append(current)

    return groups


def run_ffmpeg(
    input_video: Path,
    output_video: Path,
    output_audio: Path,
    start: float,
    end: float,
) -> None:
    output_video.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.1, end - start)

    video_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", str(input_video),
        "-t", f"{duration:.3f}",
        "-an", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "28", "-pix_fmt", "yuv420p", str(output_video),
    ]
    audio_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", str(input_video),
        "-t", f"{duration:.3f}",
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(output_audio),
    ]

    subprocess.run(video_cmd, check=True)
    subprocess.run(audio_cmd, check=True)


def target_for_chunk(
    group: list[dict[str, Any]],
    chunk_start: float,
    speaker_map: dict[str, str],
    side_role_map: dict[str, str],
) -> str:
    records: list[str] = []
    speaker_labels = []
    for cue in group:
        for segment in cue.get("segments", []):
            label = segment.get("speaker_label")
            if label and label not in speaker_labels:
                speaker_labels.append(label)

    side_ids: dict[str, str] = {}

    def speaker_id_for(label: str) -> str:
        if label in speaker_map:
            return speaker_map[label]
        if label not in side_ids:
            side_ids[label] = f"M{len(side_ids) + 1:02d}"
        return side_ids[label]

    def role_for(label: str) -> str:
        if label in side_role_map:
            return side_role_map[label]
        normalized = label.casefold()
        if any(token in normalized for token in ("同桌", "同学", "bạn cùng bàn", "classmate")):
            return "classmate"
        if any(token in normalized for token in ("保安", "保卫", "bác bảo vệ", "security")):
            return "security_guard"
        if any(token in normalized for token in ("收银", "thu ngân", "cashier")):
            return "cashier"
        if any(token in normalized for token in ("员工", "店员", "nhân viên", "staff")):
            return "shop_staff"
        if any(token in normalized for token in ("客户", "顾客", "khách", "customer")):
            return "customer"
        if any(token in normalized for token in ("旁白", "画外", "voiceover")):
            return "voiceover"
        return "side_character"

    # SPK records must precede UTT/TXT records in each target chunk.
    for label in speaker_labels:
        speaker_id = speaker_id_for(label)
        visual_desc = "unknown" if label in speaker_map else role_for(label)
        records.append(f"SPK|{speaker_id}|{visual_desc}|unknown")

    for cue in group:
        start = format_time(cue["start"] - chunk_start)
        end = format_time(cue["end"] - chunk_start)
        cue_text = clean_text(cue["text"])

        # Character/location cards such as 《秦越》《28岁》 are screen text,
        # not spoken dialogue. Keep them as captions and do not emit UTT.
        if is_screen_card(cue_text):
            records.append(f"TXT|{start}|{end}|cap|{cue_text}")
            continue

        segments = cue.get("segments") or [{"speaker_label": None, "text": cue["text"]}]
        if any(segment.get("speaker_label") is None for segment in segments):
            # An unlabelled line:90% cue is subtitle text without a reliable
            # speaker, not dialogue. Preserve it as TXT|sub and never invent
            # a speaker ID.
            kind = "sub" if cue.get("line_setting") == "line:90%" else "cap"
            records.append(f"TXT|{start}|{end}|{kind}|{cue_text}")
            continue
        for segment in segments:
            label = segment.get("speaker_label")
            if not label:
                raise ValueError("A voice segment has an empty speaker label")
            speaker_id = speaker_id_for(label)
            text = clean_text(segment.get("text", ""))
            if not text:
                continue
            records.append(
                f"UTT|{start}|{end}|{speaker_id}|unknown|unknown|{text}"
            )
        records.append(f"TXT|{start}|{end}|sub|{cue_text}")
    return "\n".join(records)


def main() -> int:
    root = Path(__file__).resolve().parent
    with (root / "prepare_config.json").open(
        "r", encoding="utf-8"
    ) as handle:
        config = json.load(handle)

    source_dir = root / config["source_dir"]
    output_dir = root / config["output_dir"]
    clips_dir = output_dir / "clips"
    speaker_map = config.get("speaker_map", {})
    side_role_map = config.get("side_role_map", {})
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    selected_episodes = set(config.get("episodes", ["EP01", "EP02", "EP03"]))

    for zh_path in sorted(source_dir.glob("*accurate.zh.vtt")):
        episode = episode_id(zh_path)
        if episode is None or episode not in selected_episodes:
            continue

        video_path = find_file(source_dir, episode, ".mp4")
        cues = read_vtt(zh_path)
        groups = group_cues(
            cues,
            float(config["max_chunk_sec"]),
            float(config["min_chunk_sec"]),
        )

        for index, group in enumerate(groups, 1):
            cue_start = group[0]["start"]
            cue_end = group[-1]["end"]
            chunk_start = max(0.0, cue_start - float(config["context_pad_sec"]))
            chunk_end = cue_end + float(config["context_pad_sec"])
            sample_id = f"{episode}_{index:05d}"
            sample_dir = clips_dir / sample_id
            video_clip = sample_dir / "video.mp4"
            audio_clip = sample_dir / "audio_16k.wav"

            if config.get("extract_media", True):
                run_ffmpeg(
                    video_path,
                    video_clip,
                    audio_clip,
                    chunk_start,
                    chunk_end,
                )

            all_records.append({
                "id": sample_id,
                "episode": episode,
                "video_path": video_clip.relative_to(output_dir).as_posix(),
                "audio_path": audio_clip.relative_to(output_dir).as_posix(),
                "source_video": video_path.relative_to(root).as_posix(),
                "chunk_start_sec": round(chunk_start, 3),
                "chunk_end_sec": round(chunk_end, 3),
                "duration_sec": round(chunk_end - chunk_start, 3),
                "prev_state": {
                    "speakers": sorted({
                        cue_segment["speaker_label"]
                        for cue in group
                        for cue_segment in cue.get("segments", [])
                        if cue_segment.get("speaker_label")
                    }),
                    "note": "Speaker labels read from accurate.zh.vtt voice tags",
                },
                "target": target_for_chunk(group, chunk_start, speaker_map, side_role_map),
                "source_cues": group,
                "weak_labels": True,
                "label_status": "subtitle_and_speaker_aligned",
            })

    rng = random.Random(int(config.get("seed", 0)))
    rng.shuffle(all_records)
    train_count = round(len(all_records) * 0.8)
    split_rows = {
        "train": all_records[:train_count],
        "validation": all_records[train_count:],
        "test": [],
    }

    for split, rows in split_rows.items():
        path = output_dir / f"{split}_multimodal.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} records written")

    manifest = output_dir / "multimodal_manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in all_records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "samples": len(all_records),
        "weak_labels": True,
        "speaker_labels": speaker_map,
        "side_role_map": side_role_map,
        "label_status": "subtitle_and_speaker_aligned",
        "max_chunk_sec": config["max_chunk_sec"],
        "seed": config.get("seed"),
        "episodes": sorted(selected_episodes),
        "splits": {
            split: len(rows) for split, rows in split_rows.items()
        },
    }
    (output_dir / "multimodal_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

