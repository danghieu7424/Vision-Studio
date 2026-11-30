"""Kaggle-side pipeline launcher; no training is started by default."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("infer", "train"), default="infer")
    parser.add_argument("--video")
    parser.add_argument("--audio")
    parser.add_argument("--prev-state", default="{}")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["PYTHONUTF8"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    dataset = Path("/kaggle/input/vision-sub-studio-multimodal")
    working = Path("/kaggle/working")
    working.mkdir(parents=True, exist_ok=True)
    if args.mode == "infer":
        if not args.video or not args.audio:
            raise SystemExit("infer requires --video and --audio")
        command = [sys.executable, "infer.py", "--video", args.video, "--audio", args.audio, "--prev-state", args.prev_state, "--adapter", str(dataset / "checkpoints/phase_b")]
    else:
        command = [sys.executable, "train.py", "--dataset-dir", str(dataset), "--output-dir", str(working)]
    result = subprocess.run(command, check=False, cwd=Path(__file__).resolve().parent)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
