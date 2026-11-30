import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTHONUTF8"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qwen-omni-utils", "decord", "av", "bitsandbytes", "peft"], check=True)

import torch
from peft import PeftModel
from transformers import BitsAndBytesConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from qwen_omni_utils import process_mm_info

DATASET = Path("/kaggle/input/vision-sub-studio-multimodal")
row = json.loads((DATASET / "validation_multimodal.jsonl").read_text(encoding="utf-8").splitlines()[0])
adapter = DATASET / "checkpoints/phase_b"
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
processor = Qwen2_5OmniProcessor.from_pretrained("Qwen/Qwen2.5-Omni-3B")
base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-Omni-3B", quantization_config=quant, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, str(adapter)).eval()
conversation = [{"role": "user", "content": [
    {"type": "video", "video": str(DATASET / row["video_path"]), "fps": 1.0, "min_pixels": 128 * 128, "max_pixels": 256 * 256},
    {"type": "audio", "audio": str(DATASET / row["audio_path"])},
    {"type": "text", "text": "Output only SPK|speaker_id|visual_desc|vocal_desc, UTT|t0|t1|speaker_id|speech_mode|confidence|text, or TXT|t0|t1|kind|text. No markdown. prev_state=" + json.dumps(row.get("prev_state", {}), ensure_ascii=False)},
]}]
text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
with torch.inference_mode():
    inputs = processor(text=text, audio=audios, images=images, videos=videos, fps=1.0, min_pixels=128 * 128, max_pixels=256 * 256, return_tensors="pt", padding=True).to(model.device)
    generated = model.generate(**inputs, max_new_tokens=384)
print(processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip())
