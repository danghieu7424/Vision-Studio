#!/usr/bin/env python3
"""Phase B: 10-sample multimodal QLoRA overfit for Qwen2.5-Omni Thinker."""
from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import random
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ["PYTHONUTF8"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from video_reader_compat import prepare_video_reader
prepare_video_reader()

try:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration, get_linear_schedule_with_warmup
    from qwen_omni_utils import process_mm_info
except ImportError as exc:
    raise SystemExit(f"Missing Phase B dependency: {exc}") from exc

SPEECH_MODES = {"oral", "monologue", "telepathy", "unknown"}
KINDS = {"sub", "cap", "ignore"}
SPEAKER_ID_RE = re.compile(r"^(?:S[0-9]{2}|S_UNKNOWN)$")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def setup_logging(path: Path) -> logging.Logger:
    logger = logging.getLogger("phase_b")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def prompt_for(row: dict[str, Any]) -> str:
    previous_state = row.get("prev_state", {})
    speakers = [
        {
            field: speaker[field]
            for field in ("id", "visual_desc", "vocal_desc")
            if field in speaker
        }
        for speaker in previous_state.get("speakers", [])
        if isinstance(speaker, dict)
    ]
    state = json.dumps({"speakers": speakers}, ensure_ascii=False)
    return (
        "Analyze the attached video and separate WAV audio. Output only pipe records: "
        "SPK|speaker_id|visual_desc|vocal_desc, UTT|t0|t1|speaker_id|speech_mode|confidence|text, "
        "or TXT|t0|t1|kind|text. speech_mode must be oral, monologue, telepathy, or unknown; "
        "kind must be sub, cap, or ignore. No markdown or explanation.\n"
        f"sample_id={row['id']}\nprev_state={state}"
    )


def conversation_for(row: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    return [{"role": "user", "content": [
        {"type": "video", "video": str(root / row["video_path"]), "fps": 1.0, "min_pixels": 128 * 128, "max_pixels": 256 * 256},
        {"type": "audio", "audio": str(root / row["audio_path"])},
        {"type": "text", "text": prompt_for(row)},
    ]}]


def make_inputs(row: dict[str, Any], root: Path, processor: Any, tokenizer: Any, device: torch.device, with_target: bool) -> tuple[Any, int]:
    conversation = conversation_for(row, root)
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
    batch = processor(text=text, audio=audios, images=images, videos=videos, fps=1.0, min_pixels=128 * 128, max_pixels=256 * 256, return_tensors="pt", padding=True).to(device)
    prompt_len = batch["input_ids"].shape[1]
    if with_target:
        target_ids = tokenizer(str(row["target"]), add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        eos_id = tokenizer.eos_token_id
        if eos_id is None:
            raise ValueError("Qwen tokenizer has no eos_token_id; cannot build a bounded target")
        if target_ids.numel() == 0 or int(target_ids[0, -1].item()) != int(eos_id):
            eos = torch.tensor([[eos_id]], dtype=target_ids.dtype, device=device)
            target_ids = torch.cat([target_ids, eos], dim=1)
        batch["input_ids"] = torch.cat([batch["input_ids"], target_ids], dim=1)
        batch["attention_mask"] = torch.cat([batch["attention_mask"], torch.ones_like(target_ids)], dim=1)
        batch["labels"] = torch.cat([torch.full((1, prompt_len), -100, dtype=torch.long, device=device), target_ids], dim=1)
    return batch, prompt_len


def schema_valid(text: str) -> bool:
    valid = False
    for line in text.splitlines():
        parts = line.strip().split("|")
        if not parts or parts[0] not in {"SPK", "UTT", "TXT"}:
            continue
        if parts[0] == "SPK" and (
            len(parts) != 4
            or not SPEAKER_ID_RE.fullmatch(parts[1])
            or not parts[2].strip()
            or not parts[3].strip()
        ):
            return False
        if parts[0] == "SPK":
            valid = True
        elif (
            parts[0] == "UTT"
            and len(parts) >= 7
            and SPEAKER_ID_RE.fullmatch(parts[3])
            and parts[4] in SPEECH_MODES
        ):
            try:
                valid = valid or float(parts[2].replace(":", "")) > float(parts[1].replace(":", ""))
            except ValueError:
                pass
        elif parts[0] == "TXT" and len(parts) >= 5 and parts[3] in KINDS:
            try:
                valid = valid or float(parts[2].replace(":", "")) > float(parts[1].replace(":", ""))
            except ValueError:
                pass
    return valid


def validation_loss(model: Any, rows: list[dict[str, Any]], media_root: Path, processor: Any, tokenizer: Any, device: torch.device) -> float:
    model.eval()
    losses = []
    with torch.inference_mode():
        for row in rows:
            batch, _ = make_inputs(row, media_root, processor, tokenizer, device, True)
            losses.append(float(model(**batch).loss.detach().cpu()))
            del batch
            torch.cuda.empty_cache()
    model.train()
    return sum(losses) / max(1, len(losses))


def main() -> int:
    root = Path(__file__).resolve().parent
    config = load_json(root / "config.json")
    log = setup_logging(root / config["log_file"])
    run_dir = root / config["output_dir"] / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    log.info("Starting Phase B multimodal QLoRA overfit")
    log.info("model=%s talker_loaded=False", config["model_name"])
    random.seed(int(config.get("seed", 42)))
    torch.manual_seed(int(config.get("seed", 42)))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Phase B")
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    log.info("GPU=%s", torch.cuda.get_device_name(0))
    log.info("vram_total_gib=%.3f", torch.cuda.get_device_properties(0).total_memory / 1024**3)
    log.info("torch=%s", torch.__version__)
    for package in ("transformers", "peft", "bitsandbytes"):
        log.info("%s=%s", package, importlib.metadata.version(package))

    dataset = resolve(root, config["dataset_dir"])
    train_rows = read_jsonl(dataset / config["train_file"])[:int(config["overfit_samples"])]
    val_rows = read_jsonl(dataset / config["validation_file"])
    log.info("train_samples=%d validation_samples=%d", len(train_rows), len(val_rows))
    processor = Qwen2_5OmniProcessor.from_pretrained(config["model_name"])
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(config["model_name"], quantization_config=quant, torch_dtype=torch.float16, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    log.info("model_load=ok")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(config["learning_rate"]), weight_decay=float(config.get("weight_decay", 0.01)))
    accumulation = int(config["gradient_accumulation_steps"])
    total_steps = ((len(train_rows) + accumulation - 1) // accumulation) * int(config["epochs"])
    scheduler = get_linear_schedule_with_warmup(optimizer, int(config.get("warmup_steps", 2)), total_steps)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for epoch in range(int(config["epochs"])):
        random.shuffle(train_rows)
        total = 0.0
        optimizer.zero_grad(set_to_none=True)
        for index, row in enumerate(train_rows, 1):
            started = time.perf_counter()
            batch, _ = make_inputs(row, dataset, processor, tokenizer, device, True)
            loss = model(**batch).loss
            (loss / accumulation).backward()
            total += float(loss.detach().cpu())
            del batch
            if index % accumulation == 0 or index == len(train_rows):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            log.info("epoch=%d sample=%d loss=%.6f step_sec=%.3f", epoch + 1, index, float(loss.detach().cpu()), time.perf_counter() - started)
        log.info("epoch=%d train_loss=%.6f", epoch + 1, total / len(train_rows))
        model.save_pretrained(run_dir); processor.save_pretrained(run_dir)

    # Persist the completed training state before any evaluator work. An
    # evaluator failure must never discard a usable adapter checkpoint.
    model.save_pretrained(run_dir)
    processor.save_pretrained(run_dir)
    val_loss = validation_loss(model, val_rows, dataset, processor, tokenizer, device)
    log.info("validation_loss=%.6f", val_loss)
    predictions_path = run_dir / "sample_predictions.jsonl"
    valid = 0
    with predictions_path.open("w", encoding="utf-8") as output:
        model.eval()
        with torch.inference_mode():
            for row in train_rows[:5]:
                batch, prompt_len = make_inputs(row, dataset, processor, tokenizer, device, False)
                generated = model.generate(
                    **batch,
                    max_new_tokens=768,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
                prediction = processor.batch_decode(generated[:, prompt_len:], skip_special_tokens=True)[0].strip()
                ok = schema_valid(prediction); valid += int(ok)
                output.write(json.dumps({"id": row["id"], "target": row["target"], "prediction": prediction, "schema_valid": ok}, ensure_ascii=False) + "\n")
                log.info("PREDICTION %s schema_valid=%s", row["id"], ok)
                log.info("Target: %s", row["target"].replace("\n", "\\n"))
                log.info("Prediction: %s", prediction.replace("\n", "\\n"))
    peak = torch.cuda.max_memory_allocated() / 1024**3
    log.info("schema_valid_rate=%d/%d=%.3f", valid, min(5, len(train_rows)), valid / max(1, min(5, len(train_rows))))
    log.info("vram_peak_gib=%.3f", peak)
    model.save_pretrained(run_dir); processor.save_pretrained(run_dir)
    (run_dir / "config_used.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("checkpoint=%s", run_dir)
    log.info("Phase B finished successfully")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"PHASE_B_ERROR={type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        raise
