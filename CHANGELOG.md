# Changelog

Tài liệu này ghi lại mọi thay đổi quan trọng của dự án **VisionSub Studio** theo chuẩn [Keep a Changelog 1.1.0](https://keepachangelog.com/vi/1.1.0/).

## [Unreleased]
> Thay đổi của v0.8.0

### Added
- Thêm API OCR-only cho `core-perception` để trích xuất captions hoặc subtitles theo ROI chuẩn hóa, khoảng thời gian nguồn và FPS; giữ các phụ thuộc ASR sau feature `asr` mặc định.
- Gắn voice tag vào cue thoại trong VTT tiếng Trung dựa trên speaker ID đã căn chỉnh từ bản dịch, giữ caption và speaker chưa xác định không gắn nhãn.
- Thêm preset `urban_teacher_romance` cho 《女教师青梅赖上我》 với quy tắc xưng hô, vai trò giảng viên, bạn thanh mai và thuật ngữ/tên riêng theo phụ đề mẫu.
- Thêm lượt Sherpa opt-in theo các cửa sổ thời gian cue thoại OCR, gộp cửa sổ chồng lấn, giữ timestamp vocal tuyệt đối và ghi evidence riêng vào báo cáo cross-check.
- Thêm CLI chẩn đoán OCR–Sherpa dùng cache sẵn có, chạy OCR-window Sherpa riêng theo time range và xuất JSON cùng VTT đề xuất phục hồi để duyệt; không tự ghép vào phụ đề.
- Thêm TUI mặc định cho binary `vss` với log cuộn, thanh cuộn, sticky follow, tiến trình theo công đoạn, màu và icon từ crate `tui`; `--cli` vẫn chạy không TUI, `--web` mở Web UI hiện có.
- Đổi tên package thư viện TUI từ `cli_gui_form` thành `tui` và đồng bộ các import trong ứng dụng, examples, tài liệu và lockfiles.
- Cập nhật kế hoạch đối chiếu subtitle OCR–Sherpa hai lượt với trạng thái triển khai opt-in, giới hạn hiện tại và các bước benchmark còn lại.

### Benchmarks
- Thử nghiệm riêng Sherpa Silero VAD v5 trên tập 128: độ chính xác tham chiếu đạt 59,73% toàn tập (RMS VAD 56,64%) nhưng 82,69% ở đoạn 30–90 giây (RMS 85,58%); không tích hợp vào pipeline.
- Mở rộng so sánh trên 12 video có đủ vocal và AI VTT: Silero đạt 84,90% tổng thể, 3/12 video qua 90%, kém RMS VAD (86,98%, 4/12); Silero chỉ thắng RMS ở 4/12 video.
- Thử Paraformer-small với cùng RMS VAD trên 12 mẫu: đạt 82,07% tổng thể, 0/12 video qua 90% và thấp hơn SenseVoice ở cả 12; decode nhanh hơn khoảng 2,6 lần nhưng một số đoạn ngắn gặp lỗi ONNX và trả kết quả rỗng; không tích hợp.
- So sánh cache trên 8 video có đủ OCR-window: accuracy theo AI VTT là OCR 89,18%, Sherpa-VAD 87,46%, OCR-window 88,94%; OCR-window chưa cải thiện baseline OCR.
- Chẩn đoán đoạn EP126 `145–183s`: OCR 20,81%, Sherpa-VAD 88,59%, OCR-window 87,25%; bỏ watermark lặp và thêm 8 cue phục hồi đề xuất đạt 71,81% trong phép thử offline, vẫn không tự ghi đè hay hợp nhất phụ đề.
- Benchmark Sherpa-VAD trên 6 tập 橙橙小爱 với VTT tiếng Trung chuẩn do người dùng cung cấp: baseline 84,99%; cấu hình tốt nhất trong 5 cấu hình đạt 86,57%, chỉ 1/6 tập qua 90%; tham chiếu được người dùng nêu là 99,98% nhưng chưa được kiểm chứng độc lập. Không đổi production; chi tiết trong `input/橙橙小爱/VAD-Sherpa-Benchmark.md`.
- So sánh ASR CPU trên vocal-clean của 6 tập 橙橙小爱: Qwen3-ASR-0.6B CER 7,30%/13:40, FunASR Paraformer-zh + FSMN-VAD + CT-Punc CER 8,38%/1:17, Sherpa text-only baseline 10,40%; FireRedASR-AED-L chỉ chạy EP01 theo phạm vi đã chọn (CER 8,87%, RTF 1,778). Không đổi production; phương pháp và giới hạn trong `input/橙橙小爱/ASR-CPU-Model-Benchmark.md`.
- Benchmark FunASR SeACo Paraformer + FSMN-VAD + CT-Transformer bằng ONNX Runtime CPU trên sáu tập: CER 9,81% (461/4.701), suy luận 68,68 giây sau warm-up, nhanh hơn PyTorch 10,6% nhưng kém hơn 1,43 điểm CER; trả timestamp ở 374/374 đoạn thoại. Lần export/tải đầu mất 227,61 giây; chưa đổi production. Chi tiết trong `input/橙橙小爱/ASR-CPU-Model-Benchmark.md`.

### Removed
- Xóa thử nghiệm Rust độc lập `crates/core-onnx` chưa tích hợp; benchmark FunASR ONNX dùng ONNX Runtime trực tiếp, còn thử nghiệm provider trước đó chỉ chạy synthetic MatMul và CPU nhanh hơn DirectML trên máy này.

### Fixed
- Ẩn cửa sổ console của tiến trình FFmpeg khi OCR trích xuất frame trên Windows.
- Nạp các cặp xưng hô tường minh từ genre profile vào graph cho prompt và QA; cache dịch cảnh nay thay đổi theo prompt/preset để không tái dùng kết quả cũ khi đổi quy tắc.
- Tạo thư mục cha cho mux stamp kể cả khi không cần stretch video, tránh báo pipeline thất bại sau khi MKV đã được mux.
- Chuyển thanh tiến trình sang cập nhật chunk MDX-Net thực tế; chỉ dùng spinner cho công đoạn chưa có tổng số bước xác định.
- Tô màu timestamp và mức độ log theo severity để gần với giao diện mẫu TUI hơn.
- Bo góc khung Pipeline, giữ khung đúng bốn dòng và thêm dấu `...` khi nội dung log vượt chiều rộng.
- Báo tiến độ OCR theo frame, Whisper/Sherpa theo đoạn hoặc cửa sổ, lọc caption theo ứng viên, TTS theo cue/chunk AAC, dịch theo cảnh và mix theo frame/chunk AAC.

## [0.7.3] — 2026-12-01

### Changed
- TTS tăng tốc tối đa `1.5x`; mặc định giữ video và phụ đề trên timeline nguồn `1x`, không freeze video theo từng câu.
- Trộn các câu TTS chồng nhau bằng float và soft-limit một lần sau khi cộng để tránh cộng bão hòa PCM theo từng cue.

### Fixed
- Căn đầu mỗi cue TTS theo timestamp nguồn thay vì cộng dồn mọi freeze trước đó; ghi `overrun_ms` để nhận biết câu vẫn vượt slot sau khi chạm trần tốc độ.
- Giữ nguyên phần đuôi audio TTS vượt thời lượng video trong track mix thay vì cắt ngắn; track video vẫn giữ tốc độ và thời lượng nguồn.
- Thêm phiên bản chính sách vào cache TTS, cache mix và mux stamp để lần chạy sau tạo lại artifact theo timeline mới, không tái sử dụng audio/video cũ.

## [0.7.2] — 2026-12-01

### Added
- Added `docs/pipeline-overview.md` with Mermaid diagrams for OCR/ASR cross-checking and the end-to-end video pipeline.
- Added 23 label-free visual/vocal speaker profiles covering every normalized character label found in EP01-EP06.
- Rebuilt the v0.5 dataset with 121 media-backed chunks (82 train / 21 validation / 18 blind-test); validation confirms all 229 `SPK` records use mapped descriptions and all 23 source labels are covered.
- Published the v0.5 payload to the private Kaggle dataset; Kaggle reports `ready`, and remote listing confirms the train/validation/test manifests, training/inference scripts, config, and media are present.
- Completed v0.5 training on Kaggle T4 (6 epochs; train loss `0.030993`, validation loss `0.090168`, sample schema `5/5`, peak VRAM `10.219 GiB`) and blind EP06 inference (18/18 chunks schema-valid, IDs conform to `Sxx`, peak VRAM `3.904 GiB`); downloaded adapter, logs, predictions, and stitched VTT as `runs/train/v0.5_ep01-05_with_ep06.zip` (147 MiB).
- Accepted the downloaded v0.5 artifact locally: ZIP CRC passes, 18/18 schema-valid rows retain cumulative state, and Rust `core-qa` matches all 71 dialogue cues by timestamp, speaker ID, and text. The Rust-normalized VTT scores CER `19.07%`, similarity `88.56%`, and speaker attribution `50/71` (`70.42%`); the raw downloaded VTT's CER is inflated by duplicate speech/subtitle tracks. Detailed per-chunk profiles and the character-level confusion matrix are in `runs/v0.5-ep01-05/EP06_acceptance_report.md`.
- Added the read-only `evaluate_ep06_v04.py` check: EP06 text CER `14.77%`, SequenceMatcher similarity `92.04%`, and speaker attribution `39/75` (`52.00%`) after anchoring IDs to their first overlapping labeled cue; only 69/75 predicted dialogue cues overlap a reference cue, and 0/75 IDs satisfy the strict ID format.
- Accepted v0.4 training and blind EP06 artifacts: 6-epoch train loss `0.168857 -> 0.027514`, validation loss `0.091142`, evaluator schema `5/5`, and peak VRAM `9.804 GiB`; the legacy permissive validator marked `18/18` chunks schema-valid, but the output used single-character IDs `S`/`A` and fails the strict speaker-ID rule.
- Generated the Rust-stitched v0.4 artifact `EP06_pred.vtt`; invalid zero-duration `UTT`/`TXT` rows were excluded before parsing, while the regex group-index fix was synchronized to both blind runners.
- Prepared v0.4 training configuration with an unmasked Qwen EOS token appended to every supervised target, explicit greedy/EOS inference, and output directory `v0.4-ep01-05`.
- Diagnosed v0.3 blind EP06 failure: training targets use stable `S01`-style IDs, while the runner prompt diverged from `train.py`; `train.py` also omitted EOS from supervised targets, so generation had no learned stop boundary. The runner now matches the training prompt and explicitly uses greedy decoding plus tokenizer EOS/PAD IDs; the existing adapter is not republished because it requires a v0.4 retrain after the EOS fix.
- Evaluated v0.3 blind EP06 inference: all 18 chunks were marked schema-invalid; generated text contained malformed `SPK`/`UTT`/`TXT` rows, prompt leakage, and truncation. A best-effort Rust stitch produced `EP06_pred.vtt` after filtering parseable rows, but it is not a passing model evaluation.
- Published the lightweight private Kaggle dataset `danghieu74/vision-sub-studio-v03-adapter` containing the v0.3 adapter, tokenizer/processor files, and blind EP06 inference runner without re-uploading media.
- Imported the v0.3 EP01-EP05 adapter artifact (`20261130-162125`) and added blind sequential EP06 inference tooling for Kaggle GPU. The runner ignores test `prev_state`, carries only generated `SPK` records between chunks, validates schema, and writes `EP06_blind_predictions.jsonl` plus `EP06_pred.vtt`.
- Reworked v0.3 dataset preparation to assign episode-local `S01`, `S02`, ... IDs by first speaker appearance, carry previous-chunk speaker state, and reserve chronological EP06 data for blind testing.
- Versioned the private Kaggle v0.3 dataset with 121 media-backed chunks: 82 train / 21 validation from EP01-EP05 and 18 chronological blind-test chunks from EP06.
- Added v0.3 preparation and validation scripts with safe handling for unvoiced `line:90%` subtitle cues as `TXT|...|sub|...`.
- Prepared v0.2 data from EP01-EP03: 67 chunks, fixed seed, 54 train / 13 validation, and all 10 speakers mapped.
- Published the v0.2 EP01-EP03 dataset files and Kaggle Draft configuration with 54 train / 13 validation samples and output directory `v0.2-ep01-03`.
- Accepted the v0.2 Kaggle artifact: 6 epochs on 54/13 samples, train loss `0.030811`, validation loss `0.100653`, schema-valid rate `5/5`, and sample peak VRAM `9.713 GiB`.
- Exported a v0.2 sample prediction to WebVTT with the `S01`/`S02` character map (`秦越`/`江筱爱`) and voice tags.
- Added `stitch_episode_vtt`/`stitch_spk_utt_txt_chunks` to merge chunk predictions onto the episode timeline, deduplicate 1-second overlaps, and resolve mapped speaker voice tags; EP01 smoke stitching covered 24 chunks.
- Thêm `export_spk_utt_txt_vtt` trong `core-qa` để chuyển trực tiếp schema `SPK|UTT|TXT` sang WebVTT, giữ thoại `line:90%`, caption `line:20%` và voice tag khi có speaker ID xác định.
- Bổ sung unit test cho voice tag, timestamp/position WebVTT và ký tự `|` trong thoại.
- Phase A multimodal smoke test completed on Colab T4 with Thinker-only Qwen2.5-Omni, decord/PyAV video compatibility, and peak VRAM of 3.818 GiB.
- Phase B multimodal QLoRA overfit completed for 10 samples and 10 epochs; training loss decreased from 0.289413 to 0.021691.
- Added the studio milestone working agreement in `AGENTS.md`.

### Changed
- Bumped the workspace version to `0.7.2`.
- Ignore generated `.playwright-mcp/` outputs and document stopping Kaggle sessions through the UI power control without calling Playwright MCP `browser_close`.
- Added profile-only descriptions to model context and made `prev_state` retain every speaker seen earlier in the episode; blind inference now merges speaker state cumulatively instead of replacing it at each chunk.
- The v0.5 dataset builder now resolves profiles by normalized source labels, with a neutral fallback for unprofiled speakers; the strict validator rejects malformed speaker IDs and missing/unknown descriptions.
- Diagnosed the previous dataset's 158 `SPK` rows with `unknown|unknown`: episode-local IDs were generated without looking up profiles, so v0.5 adds reviewed metadata keyed by normalized character labels.
- Chuyển đổi schema trong `core-types` phân biệt rõ `sub` (`line:90%`) và `cap` (`line:20%`), đồng thời không làm mất UTT không trùng với TXT caption.
- Removed per-title `speaker_map` and `side_role_map` configuration; train/validation now use EP01-EP05 and test uses EP06 only.
- Hardened chunk stitching to search the complete overlap window, so an interleaved `line:20%` caption cannot prevent duplicate dialogue coalescing.

### Fixed
- `core-vlm` retries transient API/structured-output failures, validates cue IDs and complete Vietnamese translations, and returns explicit errors instead of silently substituting source text; the UI now reports translation and cue-refresh failures.
- Watermark recurrence candidates now come only from the OCR caption track (`line:20%`), never dialogue subtitles (`line:90%`); caption-filter report version 3 invalidates cached classifications from the previous behavior.
- `core-types` now warns and skips `UTT`/`TXT` cues with non-positive duration instead of aborting episode stitching; the final sample evaluator uses greedy decoding and tokenizer EOS/PAD IDs, and both blind runners enforce `S[0-9]{2}` or `S_UNKNOWN`.
- Added the missing `re` import to the v0.5 training script's strict speaker-ID validator after the first Kaggle run exposed the startup `NameError`.
- Synchronized the corrected EP04-EP06 subtitle sources, including EP06's `00:01:32.003` `line:90%` setting; no Kaggle upload was performed.
- Đồng nhất `tokenizers` không dùng feature `esaxx_fast`/CRT tĩnh trên MSVC, tránh xung đột `/MT` và `/MD` với `ort-sys`.
- Sửa bridge freeze của `core-demux` để không làm mất mẫu và điều chỉnh thời gian attack ducking để giữ đúng độ dài/điều kiện kiểm thử.
- Raised multimodal inference and evaluator generation limits from 384 to 768 tokens to reduce end-of-chunk truncation.
- Patched Phase B evaluation to use the dataset media root and save the model/processor before evaluator execution.
- Added private Kaggle dataset packaging for 67 multimodal chunks and the Phase B adapter.
- Added Kaggle kernel metadata and a GPU-0 smoke-inference runner; the pushed kernel was still `QUEUED` after the 45-second polling limit.
- Corrected the Kaggle kernel metadata slug and pushed smoke-test version 2 after the previous queued run was cancelled.
- Published the patched training/inference scripts and v0.1 Kaggle configuration into the private multimodal dataset for direct execution in Kaggle Draft Session.
- Accepted Kaggle v0.1 pilot artifact: 6 epochs completed on 24/22 samples, train loss 0.045748, validation loss 0.114508, and schema-valid rate 5/5. Added recovered metrics and automatic timestamped adapter resolution for local inference.
- Added the `SPK|UTT|TXT` parser and chunk-to-subtitle conversion in `core-types`, plus deterministic `.ass` styles in `core-qa`; focused tests pass and v0.1 sample `.srt`/`.ass` artifacts were generated.

### Fixed
- Documented that local GT 710 (1 GiB) is post-processing-only; Qwen2.5-Omni inference must run on Kaggle T4.

## [0.7.1] — 2026-11-30

### Thêm
- Thêm hồ sơ thể loại `urban_guardian_romance`.

### Thay đổi
- Nâng phiên bản workspace lên `0.7.1`.
- Mặc định tắt Whisper qua `[asr].whisper_enabled` để giữ OCR làm mốc thời gian và tránh chạy ASR CPU kéo dài; bật lại khi cần Whisper căn/bổ sung thoại. Cập nhật model Gemini mặc định thành `gemini-3.5-flash-lite` cho project mới.

## [0.7.0] — 2026-11-29

### Thêm
- Thêm hồ sơ thể loại `urban_supernatural` cho phim đô thị linh dị/huyền nghi, với quy tắc xưng hô hiện đại và glossary thuật ngữ siêu nhiên.
- Bổ sung Sherpa SenseVoice độc lập cho luồng ASR, chạy trên vocals đã khử nhiễu; loại thẻ ngôn ngữ/cảm xúc và lưu chứng cứ riêng để đối chiếu OCR/Whisper mà không gộp hoặc sửa cue hiện có.
- Thêm lọc OCR watermark/credit lặp theo thời gian, vị trí và ngữ cảnh khung hình; chỉ xóa chính xác dòng được phân loại overlay với độ tin cậy cao, giữ nguyên cue/lời thoại còn lại và xuất báo cáo kiểm tra.

### Thay đổi
- Nâng phiên bản workspace lên `0.7.0`; mở rộng vùng OCR caption đến ranh giới vùng subtitle để không bỏ sót overlay di chuyển.

### Sửa
- Sửa `core-vlm::parse_vlm_json_response` để đọc TOON có ID dạng `CUE[n]` và cột nhãn speech-mode tùy chọn; retry khi VLM trả cấu trúc không hợp lệ.
- Khôi phục track audio gốc (không mặc định) trong MKV, đồng bộ theo video đã kéo dãn bởi `freezes.json`; track `Thuyết minh` vẫn là bản mix mặc định.
- Đổi căn tốc độ TTS sang FFmpeg `atempo`, giữ giọng nguyên bản ở tốc độ 1x khi còn khoảng trống giữa các cue và chỉ nén khi cần, theo hướng của `reference/TTS1`.
- Khớp bộ lọc TTS với tham chiếu `reference/TTS1` (60 Hz–22 kHz) để không làm tối tiếng bằng cách cắt dải cao ở 11 kHz.

## [0.6.0] — 2026-11-29

### Thêm
- Thêm crate [core-demux](file:///c:/DATA/vision-sub-studio/crates/core-demux/src/lib.rs) cho **Bước 2 (Demux)**: `demux_video` tách video bằng FFmpeg thành `.tmp_<base_name>/ori/{audio_ori.wav, video_ori.mp4}` (kèm `frames/` tuỳ chọn), đúng layout tham chiếu trong `reference/Demux`.
- Thêm `core-demux::mdx::separate_stems` chạy **UVR MDX-Net (`Kim_Vocal_2.onnx`)** hoàn toàn in-process bằng `ort` + `rustfft`: STFT 7680/hop 1024, 3072 bin, chunk 256 frame, cửa sổ Hann đối xứng, `compensate = 1.009`, `background = mix − vocals × compensate`; xuất `Audio/{vocals.wav, background.wav}` để cache và mix lại nhanh.
- Thêm `core-demux::mix::render_mix` trộn 3 luồng `dub × 1.1 + giọng gốc × 0.15 + nhạc nền × 1.2` với **soft limiter `tanh`** (knee 0.9), **auto-ducking** nhạc nền (`0.85` khi có thoại, attack 20 ms / release 350 ms), **nối nền qua freeze-frame** bằng vòng lặp crossfade 500 ms (60 ms mỗi mép) và hạ giọng gốc về 0 trong đoạn freeze.
- Thêm binary `demux` (`cargo run -p core-demux --release --bin demux`) xuất `output/<stem>.demux.mp4` (video freeze-frame + mix AAC 48 kHz) cùng `Audio/mix_stats.json` (peak trước/sau limiter, số mẫu vượt 0 dBFS, RMS từng luồng, tỉ lệ ducking).

### Thay đổi
- Thêm `rustfft = "6.4"` và crate `core-demux` vào `Cargo.toml` workspace; nâng phiên bản workspace lên `0.6.0`.
- Thêm `core-demux::pipeline::build_dub_mix` (dùng lại `ori/` + stem cache trong `.tmp_<base_name>/Audio/`) và nối vào `vision-sub-studio --cli`: track `Thuyết minh` trong `.mkv` giờ là **bản mix 3 luồng stereo 48 kHz** (`Audio/mix.aac`, limiter + ducking) thay vì `align.aac` đơn kênh khô; `force_tts`/`force_mux` buộc mix lại.
- Thêm mục `[mix]` trong `config.toml` (`dub_volume`, `original_vocal_volume`, `background_volume`, `ducking`, `duck_volume`) để chỉnh âm lượng bản mix không cần biên dịch lại; `mix.aac` chỉ được tái sử dụng khi `Audio/mix_stats.json` khớp cấu hình hiện tại. Track `Âm thanh gốc` không còn là default track (chỉ `Thuyết minh` là default) và tự động không được đóng gói vào `.mkv` khi `original_vocal_volume = 0`, để player không phát giọng gốc song song.

## [0.5.0] — 2026-11-29

### Thêm
- Thêm crate [core-tts](file:///c:/DATA/vision-sub-studio/crates/core-tts/src/lib.rs) tích hợp **VieNeu-TTS v3-Turbo ONNX** (giọng `Trúc Ly`) chạy tổng hợp và WSOLA time-stretching trên RAM (`models/TTS/`), giới hạn tốc độ tối đa `1.3x`, tự tính các điểm kéo dãn khung hình (`VideoFreezeSegment`) và xuất `.tmp_<base_name>/TTS/{Batch/dub_manifest.json, align.aac, tts_align.log}`.
- Thêm crate [core-muxing](file:///c:/DATA/vision-sub-studio/crates/core-muxing/src/lib.rs) hỗ trợ kéo dãn video theo freeze-frame (`stretch_video_if_needed`) và đóng gói thành duy nhất 1 file `.mkv` bằng **MKVToolNix (`mkvmerge.exe`)** gồm: âm thanh gốc (`zho`), thuyết minh (`vie`, default), phụ đề Việt (`vie`, default) và phụ đề Trung (`zho`).
- Thêm file cấu hình [config.toml](file:///c:/DATA/vision-sub-studio/config.toml) (có comment hướng dẫn, mặc định mọi trường, hỗ trợ cờ `force_ocr/asr/vlm/tts/mux` và chạy trực tiếp `vision-sub-studio.exe --cli`).
- Hỗ trợ xoay vòng nhiều Gemini API key từ `.key.env` (`GEMINI_API_KEY_1..9`) tự động chuyển key khi gặp `HTTP 429`.

## [0.4.0] — 2026-11-29

### Thêm
- Tái cấu trúc `core-perception::ocr` thành các module độc lập: [ocr/shared.rs](file:///c:/DATA/vision-sub-studio/crates/core-perception/src/ocr/shared.rs), [ocr/subtitles.rs](file:///c:/DATA/vision-sub-studio/crates/core-perception/src/ocr/subtitles.rs), [ocr/captions.rs](file:///c:/DATA/vision-sub-studio/crates/core-perception/src/ocr/captions.rs), và [ocr/mod.rs](file:///c:/DATA/vision-sub-studio/crates/core-perception/src/ocr/mod.rs).
- Nâng `SubtitleTracker` lên **10 fps** kèm nối khe hở che khuất (gap-bridging <= 200ms), bỏ phiếu ký tự đa khung hình (`vote_character_consensus`), bù biên thời gian ±50ms, và log tiến độ `%` theo frame.
- Nâng `CaptionTracker` lên **5 fps** kèm lọc watermark 2-phase (`> 40%` tần suất xuất hiện) và hỗ trợ gom cột chữ viết dọc.
- Xuất thêm các file kiểm tra trung gian `subtitles.zh.vtt`, `captions.zh.vtt` (trong `<input_dir>/.tmp_<base_name>/OCR/`) và `asr.zh.vtt` (trong `ASR/`).

## [0.3.0] — 2026-11-29

### Thêm
- Tích hợp **Native PaddleOCR ONNX** (`pure-onnx-ocr` + `tract-onnx`) trong [ocr.rs](file:///c:/DATA/vision-sub-studio/crates/core-perception/src/ocr.rs) đọc trực tiếp sub cứng đáy màn hình (`line:90%`) và caption thẻ tên vùng trên/giữa (`line:20%`) từ `models/OCR/{det.onnx,rec.onnx,keys.txt}` với bộ lọc pixel-diff 4fps.
- Bổ sung tham số CLI `--subtitle-roi <y_min,y_max,x_min,x_max>` và `--caption-roi <y_min,y_max,x_min,x_max>` (`OcrRoiConfig`) cùng thuật toán gom cụm nhiều thẻ caption cùng lúc theo thứ tự **trái → phải = trên → dưới** (`cluster_caption_boxes_ltr`), giữ tách dòng từng thẻ `〈...〉` qua TOON và `.vi.vtt`.
- Thêm `merge_ocr_and_asr_cues` kết hợp kết quả OCR (mốc thời gian chính xác + chữ Hán 99% + caption `line:20%`) với Whisper ASR (`models/ASR/ggml-small.bin`, bổ sung thoại thiếu và `reverb_score` độc thoại nội tâm).
- Chuyển định dạng giao tiếp VLM sang **TOON** (`id|speaker_id|listener_id|corrected_origin|vi_text`) trong `core-vlm` (kèm fallback JSON), giúp tiết kiệm ~28–30% output token và giảm xuống còn 1 keyframe/scene.

### Thay đổi
- Tổ chức lại thư mục mô hình thành `models/ASR/` và `models/OCR/`.
- Lưu toàn bộ file tạm và checkpoint theo từng video vào `<input_dir>/.tmp_<base_name>/{ASR,OCR,VLM}` thay vì `output/.work_<stem>`.

## [0.2.0] — 2026-11-29

### Thêm
- Tích hợp **Native Whisper ASR** (`whisper-rs = "0.16"`) trong `core-perception` kèm phân đoạn VAD năng lượng (`threshold = 0.018`, `hangover = 240ms`) và **token-level timestamps** (`set_token_timestamps(true)`, `set_split_on_word(true)`) để bắt mốc thời gian chính xác tới mili-giây.
- Thêm `extract_subtitle_strip` trong `core-ingestion` cắt dải phụ đề cứng đáy màn hình (`crop=iw:ih*0.22:0:ih*0.78`) gửi kèm ảnh toàn cảnh cho VLM sửa lỗi đồng âm ASR.
- Thêm `GeminiVlmBackend` (`gemini-2.5-flash` / `gemini-3-flash-preview`, `safetySettings: BLOCK_NONE`, tự động giãn cách request, backoff `429/503`, fallback số ảnh khi gặp `blockReason`) và `OpenAiCompatibleBackend` trong `core-vlm`.
- Thêm cơ chế **Scene Checkpoint & Resume** (`output/.work_<stem>/raw_cues.json`, `scene_XXX.json`) và nạp biến môi trường an toàn từ `.env` (`.gitignore` đã loại trừ `.env`).
- Thêm kiểm tra `QaLintError::UntranslatedChinese` trong `PronounLinter` (`core-qa`) để chặn hoàn toàn chữ Hán còn sót trong `vi_text`.

### Thay đổi
- Loại bỏ phụ thuộc gọi `reference/OCR/ocr-cli/ocr-cli.exe` khỏi pipeline chạy thật; thư mục `reference/` chỉ dùng để tham khảo kiến trúc.
- Chế độ mặc định chỉ xuất file `.vi.vtt` (kèm `line:90%` cho thoại) thay vì xuất thêm `.vi.srt`.
- Tối ưu kích thước keyframe `426x240` và timeout `900s` cho `OllamaVlmBackend`.

## [0.1.0] — 2026-11-28

### Thêm
- Khởi tạo Cargo Workspace gồm 7 crates: `core-types`, `core-ingestion`, `core-perception`, `core-ontology`, `core-vlm`, `core-qa`, và `desktop-app`.
- Thêm hệ thống **Genre Cartridges** động (`genres/xianxia_tutien.toml`, `genres/historical_drama.toml`, `genres/modern_youth.toml`).
- Thêm `DirectedRelationshipGraph` (`petgraph`), `SeriesStateStack`, và `ScenePresenceStack` trong `core-ontology` để khóa chiều xưng hô một chiều (`Speaker -> Listener`).
- Thêm `PronounLinter`, `calculate_cps`, `wrap_two_lines`, `export_vi_vtt`, `export_srt`, và `parse_vtt_cues` kèm property-based tests (`proptest`) trong `core-qa`.
- Thêm `compute_reverb_score` (DSP autocorrelation), `classify_speech_mode`, và bộ gọi `reference/OCR/ocr-cli/ocr-cli.exe` trong `core-perception`.
- Thêm `VramOrchestrator` (RAII `Drop`), `OllamaVlmBackend`, `GlossaryFallbackBackend`, và `translate_scene_with_qa` trong `core-vlm`.
- Thêm Local Axum Server + CLI runner (`vision-sub-studio --cli`) nhúng giao diện Hybrid FSD + Atomic SCSS Glassmorphism (`frontend/dist`) qua `rust-embed`.

