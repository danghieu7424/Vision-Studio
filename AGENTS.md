# Studio working agreement

This repository uses milestone-based delivery. At every completed milestone:

1. Update `CHANGELOG.md` using the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.
2. Report exactly four short lines: `Kết quả`, `Chỉ số`, `Artifact tạo ra`, and `Bước tiếp theo`.
3. Run `git add` and `git commit` for the source and documentation changes belonging to that milestone.

Training runs must not be started without an explicit request. A failed evaluator does not erase a completed checkpoint; save artifacts before evaluation whenever possible.

## Inference architecture

- Kaggle GPU T4 is the execution target for Qwen training and batch multimodal inference.
- The local machine (GeForce GT 710, 1 GiB VRAM) does not run PyTorch/CUDA inference; it only performs Rust post-processing through `core-types`, `core-vlm`, and `core-qa`.

## Kaggle operation

- Keep Kaggle credentials only at `%USERPROFILE%\\.kaggle\\kaggle.json`; never commit or print the token.
- Upload private datasets with the metadata in `kaggle_runner/` and verify the dataset file listing before pushing a kernel.
- Kaggle kernels must set `CUDA_VISIBLE_DEVICES=0`, install the pinned media/QLoRA dependencies, map `/kaggle/input/<dataset>` explicitly, and write logs/artifacts to `/kaggle/working/`.
- A smoke inference kernel may be pushed before training. Do not create a training trigger or start a training kernel without explicit approval.
- When polling Kaggle, use the notebook URL slug and stop after the agreed timeout; report `QUEUED`, `RUNNING`, `COMPLETE`, or `ERROR` exactly as returned by the CLI.
- For Kaggle notebooks managed through Playwright MCP, stop the Kaggle Session using the UI power control when finished; do not call Playwright MCP `browser_close` because it can terminate the MCP process.
