"""Speaker diarization via pyannote.audio.

Loads the audio in-memory (so torchcodec FFmpeg-version mismatches don't matter),
runs pyannote, returns canonical DiarizationResult.

We default to community-1 (the pyannote 4.x flagship; better than 3.1) and fall back
to speaker-diarization-3.1 if community-1 isn't accessible.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
import torch

from .schema import DiarizationResult, DiarizationTurn


@dataclass
class DiarizeConfig:
    model: str = "pyannote/speaker-diarization-community-1"
    fallback_model: str = "pyannote/speaker-diarization-3.1"
    device: str = "cuda"
    device_index: int = 0
    min_speakers: int | None = None
    max_speakers: int | None = None
    num_speakers: int | None = None


_PIPELINE_CACHE: dict = {}


def _load_pipeline(cfg: DiarizeConfig):
    from pyannote.audio import Pipeline

    key = (cfg.model, cfg.device, cfg.device_index)
    if key in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[key]

    last_err: Exception | None = None
    for model_id in (cfg.model, cfg.fallback_model):
        try:
            pipe = Pipeline.from_pretrained(model_id)
            if pipe is None:
                raise RuntimeError(f"Pipeline.from_pretrained returned None for {model_id} (token / gating issue?)")
            pipe.to(torch.device(f"{cfg.device}:{cfg.device_index}"))
            _PIPELINE_CACHE[key] = pipe
            return pipe
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
    raise RuntimeError(f"Failed to load any diarization model: {last_err!r}")


def diarize(audio_path: Path, cfg: DiarizeConfig) -> DiarizationResult:
    pipe = _load_pipeline(cfg)
    waveform, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    # soundfile returns (frames, channels); pyannote wants (channels, frames)
    waveform_t = torch.from_numpy(waveform.T).contiguous()

    audio_in = {"waveform": waveform_t, "sample_rate": int(sr)}
    diar_kwargs = {}
    if cfg.num_speakers is not None:
        diar_kwargs["num_speakers"] = cfg.num_speakers
    else:
        if cfg.min_speakers is not None:
            diar_kwargs["min_speakers"] = cfg.min_speakers
        if cfg.max_speakers is not None:
            diar_kwargs["max_speakers"] = cfg.max_speakers

    t0 = time.perf_counter()
    output = pipe(audio_in, **diar_kwargs)
    elapsed = time.perf_counter() - t0

    # pyannote 4.x returns DiarizeOutput(speaker_diarization, exclusive_speaker_diarization, ...).
    # 3.x returns an Annotation directly. Handle both.
    annotation = getattr(output, "speaker_diarization", output)

    turns: list[DiarizationTurn] = []
    speakers: set[str] = set()
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append(DiarizationTurn(start=float(turn.start), end=float(turn.end), speaker=str(speaker)))
        speakers.add(str(speaker))

    duration = waveform.shape[0] / sr
    return DiarizationResult(
        audio_path=str(audio_path),
        audio_duration_s=float(duration),
        model=getattr(pipe, "_pretrained_model_id", cfg.model),
        compute_seconds=elapsed,
        rtf=elapsed / duration if duration > 0 else 0.0,
        turns=turns,
        num_speakers=len(speakers),
    )
