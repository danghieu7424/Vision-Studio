# Studio working agreement

This repository uses milestone-based delivery. At every completed milestone:

1. Update `CHANGELOG.md` using the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.
2. Report exactly four short lines: `Kết quả`, `Chỉ số`, `Artifact tạo ra`, and `Bước tiếp theo`.
3. Run `git add` and `git commit` for the source and documentation changes belonging to that milestone.

Training runs must not be started without an explicit request. A failed evaluator does not erase a completed checkpoint; save artifacts before evaluation whenever possible.
