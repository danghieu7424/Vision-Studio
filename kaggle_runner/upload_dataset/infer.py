#!/usr/bin/env python3
"""Run Qwen2.5-Omni Thinker + LoRA on one video/audio pair.

Example:
  python infer.py --video clip.mp4 --audio clip.wav --prev-state '{"speakers": []}'
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ["PYTHONUTF8"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from video_reader_compat import prepare_video_reader
prepare_video_reader()

import torch
from peft import PeftModel
from transformers import BitsAndBytesConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from qwen_omni_utils import process_mm_info

def resolve_adapter(path: Path) -> Path:
    if (path / "adapter_model.safetensors").exists():
        return path
    candidates = sorted(
        (child for child in path.iterdir() if child.is_dir() and (child / "adapter_model.safetensors").exists()),
        key=lambda child: child.name,
        reverse=True,
    ) if path.is_dir() else []
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No adapter_model.safetensors found under {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--prev-state", default="{}", help="JSON string or path to a JSON file")
    parser.add_argument("--adapter", default="runs/v0.1-pilot", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    args = parser.parse_args()
    prev_state = Path(args.prev_state).read_text(encoding="utf-8") if Path(args.prev_state).exists() else args.prev_state
    if not args.video.exists() or not args.audio.exists():
        raise FileNotFoundError(f"Missing media: {args.video} / {args.audio}")
    args.adapter = resolve_adapter(args.adapter)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the 4-bit inference path")

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(args.model, quantization_config=quant, torch_dtype=torch.float16, device_map="auto")
    model = PeftModel.from_pretrained(base, str(args.adapter))
    model.eval()
    conversation = [{"role": "user", "content": [
        {"type": "video", "video": str(args.video), "fps": 1.0, "min_pixels": 128 * 128, "max_pixels": 256 * 256},
        {"type": "audio", "audio": str(args.audio)},
        {"type": "text", "text": "Output only SPK|speaker_id|visual_desc|vocal_desc, UTT|t0|t1|speaker_id|speech_mode|confidence|text, or TXT|t0|t1|kind|text. speech_mode=oral|monologue|telepathy|unknown; kind=sub|cap|ignore. No markdown. prev_state=" + prev_state},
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
    print(processor.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)[0].strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
