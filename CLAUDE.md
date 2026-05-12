# Setup brief — for a fresh Claude Code instance

You are setting up `akhbar-chacha` (PCSS pipeline) on a new machine. Read this first, then the user-facing `README.md`. This doc is the operator brief; the README is the API.

## What this repo is

GPU-accelerated transcription + diarization for Urdu / code-switched Pakistani news video. Stack choice and parameters were settled empirically — **do not re-tune defaults without re-reading `eval/full_compare.md`**. The decisions and their evidence are summarised in `README.md` under "Why these choices".

## Hard prerequisites (must exist before any Python install)

- **NVIDIA GPU + driver** supporting CUDA 12.8 wheels. Validated on RTX PRO 6000 Blackwell (96 GB), driver 595.71.05. Older Ampere/Hopper cards work too; you may need to swap torch's CUDA wheel.
- **`ffmpeg` and `ffprobe` on PATH.** `pipeline/audio.py` shells out to both via `subprocess`. Static build from johnvansickle.com/ffmpeg is what's deployed. `ffmpeg -version` should report 7.x or newer.
- **Python 3.12.** Validated on 3.12.3. Don't drop below 3.10.
- **Hugging Face account with two gated models accepted** (this is a manual web action — you cannot script it; ask the user to complete it if not already done):
  - `pyannote/speaker-diarization-community-1` (primary)
  - `pyannote/speaker-diarization-3.1` (fallback)
- **HF token** at `~/.cache/huggingface/token` (default `huggingface-cli login` location). `pipeline/diarize.py` reads it implicitly.

## Install

Use `uv` if available — it's how the source machine is set up. Falls back to `python -m venv` + `pip` if not.

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt --python .venv/bin/python
```

Verify versions:

```bash
.venv/bin/python -c "import faster_whisper, pyannote.audio, torch, ctranslate2; \
  print('fw', faster_whisper.__version__, 'pyannote', pyannote.audio.__version__, \
  'torch', torch.__version__, 'ct2', ctranslate2.__version__)"
```

Expected: `fw 1.2.1 pyannote 4.0.4 torch 2.11.0+cu128 ct2 4.7.1`.

A `torchcodec` "could not load libtorchcodec / libavutil.so.NN not found" warning at import is **expected and harmless** — `pipeline/diarize.py` loads audio in-memory via `soundfile` precisely to avoid that path. Do not chase it.

## Smoke test before any real batch

You need one short mp4 to validate end-to-end. The source machine kept `test-data/pggnd0SbM6A.mp4` (~7 min Geo News clip) — it's `.gitignore`'d so you'll need to grab one yourself. Any Urdu news mp4 works.

```bash
.venv/bin/python scripts/transcribe.py /path/to/short.mp4 --run-tag smoke
```

After it returns, check `work/<video_id>/smoke/transcript.srt` for nastaliq output and `[SPEAKER_xx]` tags. If diarization fails with `Pipeline.from_pretrained returned None`, the HF model gating wasn't accepted — go back to prerequisites.

## Batch run

`run_transcription.sh` is the canonical entry point. Edit `VIDEO_DIRS` and `GPUS` at the top of the file before running. The GPU sweet spot is **2 workers per GPU** (`--gpus 0,0,1,1` for two cards). One worker per GPU loses ~40% throughput; three saturates compute with no gain.

Resumability is automatic: re-running skips any video whose `work/<id>/<run_tag>/merged.json` already exists. To force a re-run, delete that file (or the whole run_tag dir).

## What lives where (and what's not in the repo)

The following are `.gitignore`'d on purpose — recreate them locally as needed:

- `.venv/` — your install
- `models/` — local CT2 model conversions (only needed if you use `scripts/convert_models.py` on a HF Whisper fine-tune; vanilla `large-v3` downloads automatically via faster-whisper)
- `work/` — all pipeline outputs (audio, asr.json, diarization.json, merged.json, SRT, CSV). Per-video; per-stage cached
- `logs/` — JSONL run logs from `scripts/batch.py`
- `test-data/` — sample inputs

The repo itself contains only the code, the README, the comparison reports in `eval/`, and this file.

## Things that have already been tried and rejected

When the user asks you to "try" any of these, push back and quote the evidence in `eval/full_compare.md` before re-running anything:

- **`kingabzpro/whisper-large-v3-urdu` fine-tune.** Produces English translations on real Geo News audio instead of Urdu transcripts. Worse than the base model. Do not re-introduce.
- **`beam_size=1`.** Saves ~30% compute but flips correct tokens to phonetic garbage ("چیف جسٹس" → "چیف شاستس"). The validated default is `beam_size=5`.
- **`initial_prompt` for English code-switching.** Successfully induces Latin-script English output but triggers compression-ratio spikes (hallucination) on long videos. Off by default; revisit only with a hallucination metric in hand.
- **`condition_on_previous_text=True`.** No-op under `BatchedInferencePipeline` — each VAD segment decodes independently, so cross-segment conditioning never fires. Don't waste time toggling it.
- **Removing `--max-speakers`.** Pyannote over-segments anchor-only news clips (eight "speakers" on a seven-minute anchor + reporter bulletin, from intro stings). The validated cap is 5.

## Known caveats to surface to the user, not silently work around

- Whisper transliterates code-switched English into Urdu script when `language="ur"` is forced. This matches Pakistani news transcript convention but loses fidelity for technical English. The user knows; don't "fix" it.
- yt-dlp video-only fragments (`*.fNNN.mp4`) have no audio stream. `pipeline/audio.py` detects this and the batch records `skipped: no_audio_stream`. Not an error.
- Pyannote `SPEAKER_xx` IDs are **per-video only** — `SPEAKER_00` in video A is not the same person as `SPEAKER_00` in video B. Cross-video identity needs a separate speaker-recognition step.

## When in doubt

Read `README.md` (user-facing throughput + usage), then `eval/full_compare.md` (empirical justification for every default). The first prod batch ran 2,606 videos / 292.5 h of audio with 100% success on this stack — the validation budget is spent; the parameters are not a research question anymore.
