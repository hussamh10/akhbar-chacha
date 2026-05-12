# PCSS Pipeline — Urdu News Video Transcription

GPU-accelerated transcription + speaker diarization for Urdu / code-switched
Pakistani news video. Designed for 100K-scale corpora.

## Stack

- **ASR**: `faster-whisper` (CTranslate2) with `large-v3`, batched VAD inference
- **Diarization**: `pyannote.audio 4.x` (`speaker-diarization-community-1`)
- **Decoding**: `language="ur"` forced, `beam_size=5`, `condition_on_previous_text=False`,
  VAD pre-segmentation (Silero v5 via faster-whisper), word-level timestamps

## Why these choices

See `eval/full_compare.md` and the project memory for the empirical A/B that
landed us here. Short version:

- **Vanilla `large-v3` beats Common-Voice fine-tunes on news.** The `kingabzpro/whisper-large-v3-urdu`
  fine-tune produced English translations instead of Urdu transcriptions on real
  news audio. Don't use it.
- **`beam_size=5` > `beam_size=1`** on Geo News bulletins. Concrete example: beam=1
  produced "چیف شاستس" (nonsense), beam=5 produced "چیف جسٹس" (correct). Cost: ~30%
  slower; worth it.
- **`initial_prompt` for code-switching is risky.** It successfully induces Latin-script
  English in output but triggers compression-ratio spikes (hallucination) on long
  videos. Default off.
- **`condition_on_previous_text` is a no-op with `BatchedInferencePipeline`.** Each
  VAD segment decodes independently, so cross-segment conditioning never engages.

## Throughput

Measured on 2× RTX PRO 6000 Blackwell (96 GB each), 12 Geo News videos totaling 74 min:

| workers | aggregate xRT | wall time on 12 vids | sweet spot |
|---|---:|---:|---|
| 1 worker × 2 GPUs | 95× | 47s | |
| 2 workers × 2 GPUs | **156×** | **28s** | ✅ |
| 3 workers × 2 GPUs | 139× | 32s | (compute-saturated) |

For 100K videos averaging 10 min each (≈ 16,667 hours of audio):
- Single GPU, 2 workers: ~9 days
- Dual GPU, 2 workers each (sweet spot): **~4.5 days**

For 5–7 min averages (typical Pakistani news bulletin), divide by ~1.5–2.

## Layout

```
pipeline/             # importable package
  audio.py            # ffmpeg → 16kHz mono WAV; handles "-foo.mp4" filenames
  schema.py           # canonical TranscriptionResult / DiarizationResult
  asr.py              # faster-whisper BatchedInferencePipeline + AsrConfig
  diarize.py          # pyannote 4.x; loads audio in-memory to dodge torchcodec warnings
  merge.py            # max-overlap speaker assignment per word/segment
  format.py           # JSON → SRT, CSV
  runner.py           # single-video stage orchestrator (per-stage caching)
  batch.py            # multi-GPU producer/consumer for many videos

scripts/
  transcribe.py       # one-video CLI
  batch.py            # many-video CLI (multi-GPU)
  compare.py          # A/B harness across ASR configs
  convert_models.py   # HuggingFace → CT2 conversion for non-Systran models

work/<video_id>/
  audio.wav           # extracted (cached, shared across run_tags)
  diarization.json    # cached, shared across run_tags
  <run_tag>/
    asr.json          # canonical ASR output for this stack/run
    merged.json       # ASR + speaker labels (this is the "done" marker)
    transcript.srt    # human-friendly with [SPEAKER_xx] tags
    transcript.csv    # one row per segment

eval/                 # comparison reports
logs/                 # per-batch JSONL run logs
models/               # local CT2-converted checkpoints
```

## Usage

Single video:
```
.venv/bin/python scripts/transcribe.py /path/to/video.mp4 --run-tag prod
```

Batch on a directory, both GPUs, 2 workers each:
```
.venv/bin/python scripts/batch.py \
  --video-dir /data/hussam/PCSS/videos/@geonews \
  --gpus 0,0,1,1 \
  --run-tag prod \
  --log-file logs/batch.jsonl
```

A/B compare ASR stacks (edit `stacks()` in `scripts/compare.py` to tweak):
```
.venv/bin/python scripts/compare.py --video v1.mp4 --video v2.mp4 \
  --report eval/compare.md
```

## Resumability

`scripts/batch.py` skips any video whose `work/<id>/<run_tag>/merged.json` already
exists. Crashes mid-batch are safe — just re-run the same command.

To force a re-run of a specific video, delete its `merged.json` (or the whole
`work/<id>/<run_tag>/` directory).

## Known caveats

- `pyannote/speaker-diarization-community-1` over-segments news (8 speakers on a
  7-min anchor+reporter clip from intro stings). Always pass `--max-speakers`
  (5 is a reasonable cap for news bulletins).
- Whisper transliterates code-switched English words into Urdu script when
  `language="ur"` is forced. This matches Pakistani news transcript convention
  but loses fidelity for technical English terms. Use `--initial-prompt` to
  bias toward Latin-script English at the cost of higher hallucination risk.
- Videos lacking an audio stream (yt-dlp video-only fragments like
  `*.f136.mp4`) are detected and skipped; status is logged with `skipped:
  no_audio_stream`.
- HuggingFace token is read from `~/.cache/huggingface/token`. Pyannote models
  are gated; user must accept their terms on the HF page first.
