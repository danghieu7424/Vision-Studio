"""Video-reader compatibility for Colab/Python versions with new torchvision.

Qwen's media helper prefers decord, but some Python 3.13 runtimes cannot install
the decord wheel.  In that case qwen-omni-utils may fall back to
``torchvision.io.read_video`` even though newer torchvision releases removed it.
This module installs the optional readers and supplies a small PyAV-compatible
replacement with torchvision's return contract.
"""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
import sys
from typing import Any


def ensure_video_backends() -> None:
    """Install decord and PyAV when they are not already available."""
    missing: list[str] = []
    for import_name, package_name in (("decord", "decord"), ("av", "av")):
        try:
            importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(package_name)
    if missing:
        print("video_backend_installing=" + " ".join(missing), flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *missing],
            check=True,
        )
        print("video_backend_install=ok", flush=True)


def _read_video_with_av(
    filename: str,
    start_pts: float = 0,
    end_pts: float | None = None,
    pts_unit: str = "pts",
    output_format: str = "TCHW",
    **_: Any,
):
    """Return ``(video, audio, info)`` using torchvision's read_video contract."""
    import av
    import torch

    video_frames = []
    audio_chunks = []
    video_fps = None
    audio_fps = None

    with av.open(filename) as container:
        video_stream = next((s for s in container.streams if s.type == "video"), None)
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if video_stream is None:
            raise RuntimeError(f"No video stream found in {filename}")
        video_fps = float(video_stream.average_rate or 0) or None
        if audio_stream is not None:
            audio_fps = int(audio_stream.rate or 0) or None

        start_sec = float(start_pts)
        end_sec = None if end_pts is None else float(end_pts)
        if pts_unit == "pts":
            if video_stream.time_base is not None:
                start_sec *= float(video_stream.time_base)
                if end_sec is not None:
                    end_sec *= float(video_stream.time_base)

        for frame in container.decode(video=0):
            timestamp = frame.time
            if timestamp is None:
                continue
            if timestamp < start_sec:
                continue
            if end_sec is not None and timestamp > end_sec:
                break
            video_frames.append(torch.from_numpy(frame.to_ndarray(format="rgb24")))

        # Decode audio separately; qwen-omni-utils can also receive a separate
        # WAV path, but returning audio here preserves torchvision semantics.
        if audio_stream is not None:
            with av.open(filename) as audio_container:
                for frame in audio_container.decode(audio=0):
                    if frame.time is not None and frame.time < start_sec:
                        continue
                    if end_sec is not None and frame.time is not None and frame.time > end_sec:
                        break
                    array = frame.to_ndarray()
                    audio_chunks.append(torch.from_numpy(array))

    if video_frames:
        video = torch.stack(video_frames, dim=0)
    else:
        video = torch.empty((0, 0, 0, 3), dtype=torch.uint8)
    if output_format.upper() == "TCHW" and video.ndim == 4:
        video = video.permute(0, 3, 1, 2).contiguous()

    if audio_chunks:
        audio = torch.cat(audio_chunks, dim=-1)
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
    else:
        audio = torch.empty((0, 0), dtype=torch.float32)

    info = {
        "video_fps": video_fps,
        "audio_fps": audio_fps,
    }
    return video, audio, info


def prepare_video_reader() -> None:
    """Select decord and install the PyAV fallback before Qwen imports."""
    os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
    ensure_video_backends()

    import torchvision

    if not hasattr(torchvision.io, "read_video"):
        torchvision.io.read_video = _read_video_with_av
        print("video_reader=pyav_torchvision_shim", flush=True)
    else:
        print("video_reader=torchvision.read_video", flush=True)
