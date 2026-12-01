#!/usr/bin/env python3
"""Blind sequential EP06 inference for the v0.3 adapter.

This script deliberately ignores ``prev_state`` stored in test_multimodal.jsonl.
Only SPK records generated for the previous chunk are carried forward.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

os.environ["PYTHONUTF8"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch


SPK_RE = re.compile(r"^SPK\|([^|\r\n]+)\|([^|\r\n]*)\|([^|\r\n]*)$")
UTT_RE = re.compile(r"^UTT\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|([^|]+)\|(.*)$")
TXT_RE = re.compile(r"^TXT\|([^|]+)\|([^|]+)\|([^|]+)\|(.*)$")
SPEAKER_ID_RE = re.compile(r"^(?:S[0-9]{2}|S_UNKNOWN)$")


def resolve_adapter(path: Path) -> Path:
    if (path / "adapter_model.safetensors").exists():
        return path
    candidates = sorted(
        (p for p in path.rglob("adapter_model.safetensors")),
        key=lambda p: str(p), reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No adapter_model.safetensors under {path}")
    return candidates[0].parent


def generated_speakers(prediction: str) -> list[dict[str, str]]:
    result = []
    seen = set()
    for line in prediction.splitlines():
        m = SPK_RE.match(line.strip())
        if m and SPEAKER_ID_RE.fullmatch(m.group(1)) and m.group(1) not in seen:
            seen.add(m.group(1))
            result.append({"id": m.group(1), "visual_desc": m.group(2), "vocal_desc": m.group(3)})
    return result


def merge_speaker_state(state: dict, prediction: str) -> dict:
    speakers = {
        speaker["id"]: speaker
        for speaker in state.get("speakers", [])
        if SPEAKER_ID_RE.fullmatch(speaker.get("id", ""))
    }
    for speaker in generated_speakers(prediction):
        speakers[speaker["id"]] = speaker
    return {"speakers": list(speakers.values())}


def prompt_for(row: dict, state: dict) -> str:
    return (
        "Analyze the attached video and separate WAV audio. Output only pipe records: "
        "SPK|speaker_id|visual_desc|vocal_desc, UTT|t0|t1|speaker_id|speech_mode|confidence|text, "
        "or TXT|t0|t1|kind|text. speech_mode must be oral, monologue, telepathy, or unknown; "
        "kind must be sub, cap, or ignore. No markdown or explanation.\n"
        f"sample_id={row['id']}\nprev_state={json.dumps(state, ensure_ascii=False)}"
    )


def schema_valid(raw: str) -> bool:
    seen = False
    for line in raw.splitlines():
        if not line.strip():
            continue
        if line.startswith("SPK|"):
            m = SPK_RE.match(line)
            if not m or not SPEAKER_ID_RE.fullmatch(m.group(1)):
                return False
            seen = True
        elif line.startswith("UTT|"):
            m = UTT_RE.match(line)
            if (
                not m
                or not SPEAKER_ID_RE.fullmatch(m.group(3))
                or m.group(4) not in {"oral", "monologue", "telepathy", "unknown"}
            ):
                return False
            seen = True
        elif line.startswith("TXT|"):
            m = TXT_RE.match(line)
            if not m or m.group(3) not in {"sub", "cap", "ignore"}:
                return False
            seen = True
        else:
            return False
    return seen


def ts_seconds(value: str) -> float:
    h, m, s = value.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def vtt_time(seconds: float) -> str:
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def stitch_episode_vtt(rows: list[dict], speaker_map: dict[str, str], overlap: float = 1.0) -> str:
    cues = []
    for row in rows:
        offset = float(row["chunk_start_sec"])
        for line in row["prediction"].splitlines():
            m = UTT_RE.match(line.strip())
            if m:
                cues.append((offset + ts_seconds(m.group(1)), offset + ts_seconds(m.group(2)), "utt", m.group(3), m.group(6), m.group(4)))
                continue
            m = TXT_RE.match(line.strip())
            if m and m.group(3) != "ignore":
                cues.append((offset + ts_seconds(m.group(1)), offset + ts_seconds(m.group(2)), "txt", "", m.group(4), ""))
    cues.sort(key=lambda x: (x[0], x[1]))
    kept = []
    for cue in cues:
        duplicate = next((i for i in range(len(kept) - 1, -1, -1)
                          if kept[i][0] + overlap >= cue[0]
                          and kept[i][2:] == cue[2:]
                          and abs(kept[i][0] - cue[0]) <= overlap), None)
        if duplicate is not None:
            old = kept[duplicate]
            kept[duplicate] = (min(old[0], cue[0]), max(old[1], cue[1]), *old[2:])
        else:
            kept.append(cue)
    out = ["WEBVTT", ""]
    for i, (start, end, kind, speaker, text, mode) in enumerate(kept, 1):
        if kind == "txt":
            payload, setting = text, "line:20%"
        else:
            name = speaker_map.get(speaker, speaker)
            payload = f"<v {name}>{text}" if name and name.lower() not in {"unknown", "s_unknown"} else text
            setting = "line:90%"
        out += [f"{i}", f"{vtt_time(start)} --> {vtt_time(end)} {setting}", payload, ""]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/runs/v0.3-ep01-05"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    args = ap.parse_args()
    sys.path.insert(0, str(args.dataset_dir))
    from video_reader_compat import prepare_video_reader
    prepare_video_reader()
    from peft import PeftModel
    from transformers import BitsAndBytesConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    from qwen_omni_utils import process_mm_info
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "blind_inference.log"
    def log(message: str) -> None:
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for blind EP06 inference")
    adapter = resolve_adapter(args.adapter_dir)
    rows = [json.loads(line) for line in (args.dataset_dir / "test_multimodal.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = sorted((r for r in rows if r.get("episode") == "EP06"), key=lambda r: float(r["chunk_start_sec"]))
    if len(rows) != 18:
        raise RuntimeError(f"Expected 18 EP06 chunks, found {len(rows)}")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(args.model, quantization_config=quant, torch_dtype=torch.float16, device_map="auto")
    model = PeftModel.from_pretrained(base, str(adapter))
    model.eval()
    state = {"speakers": []}
    predictions = []
    for index, row in enumerate(rows, 1):
        video = args.dataset_dir / row["video_path"]
        audio = args.dataset_dir / row["audio_path"]
        conversation = [{"role": "user", "content": [
            {"type": "video", "video": str(video), "fps": 1.0, "min_pixels": 128 * 128, "max_pixels": 256 * 256},
            {"type": "audio", "audio": str(audio)},
            {"type": "text", "text": prompt_for(row, state)},
        ]}]
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
        with torch.inference_mode():
            inputs = processor(text=text, audio=audios, images=images, videos=videos, fps=1.0, min_pixels=128 * 128, max_pixels=256 * 256, return_tensors="pt", padding=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            generated = model.generate(
                **inputs,
                max_new_tokens=768,
                do_sample=False,
                eos_token_id=processor.tokenizer.eos_token_id,
                pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
            )
        prediction = processor.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)[0].strip()
        valid = schema_valid(prediction)
        predictions.append({"id": row["id"], "episode": "EP06", "chunk_start_sec": row["chunk_start_sec"], "prediction": prediction, "prev_state_used": state, "schema_valid": valid})
        state = merge_speaker_state(state, prediction)
        log(f"chunk={index}/18 id={row['id']} schema_valid={valid} speakers={json.dumps(state['speakers'], ensure_ascii=False)}")
    out_jsonl = args.output_dir / "EP06_blind_predictions.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in predictions) + "\n", encoding="utf-8")
    valid_count = sum(1 for p in predictions if p["schema_valid"])
    (args.output_dir / "EP06_pred.vtt").write_text(stitch_episode_vtt(predictions, {}), encoding="utf-8")
    log(f"schema_valid_rate={valid_count}/{len(predictions)}")
    log(f"peak_vram_gib={torch.cuda.max_memory_allocated() / 1024**3:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
