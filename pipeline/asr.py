"""ASR via faster-whisper, with batched inference for throughput.

Returns canonical TranscriptionResult. Decoding params follow the Urdu-news research:
language='ur' forced (Whisper confuses Urdu with Hindi otherwise), beam_size=1 reduces
hallucinations, condition_on_previous_text=False kills repetition cascades, VAD pre-
segmentation prevents hallucinated text on silence/music beds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from faster_whisper import BatchedInferencePipeline, WhisperModel

from .schema import Segment, TranscriptionResult, Word


@dataclass
class AsrConfig:
    model: str = "large-v3"        # or HF repo id; CT2-converted weights downloaded on first use
    device: str = "cuda"
    device_index: int = 0
    compute_type: str = "float16"  # float16 on Blackwell; int8_float16 to halve VRAM
    language: str = "ur"
    beam_size: int = 1
    batch_size: int = 16           # for BatchedInferencePipeline; fits comfortably on 96GB
    no_speech_threshold: float = 0.6
    compression_ratio_threshold: float = 2.4
    log_prob_threshold: float = -1.0
    condition_on_previous_text: bool = False
    vad_filter: bool = True
    vad_min_silence_ms: int = 500
    word_timestamps: bool = True
    initial_prompt: str | None = None
    multilingual: bool = False     # set True if the model supports multilingual code-switching mode

    def fingerprint(self) -> dict:
        d = self.__dict__.copy()
        return d


_MODEL_CACHE: dict[tuple, WhisperModel] = {}


def _load_model(cfg: AsrConfig) -> WhisperModel:
    key = (cfg.model, cfg.device, cfg.device_index, cfg.compute_type)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = WhisperModel(
            cfg.model,
            device=cfg.device,
            device_index=cfg.device_index,
            compute_type=cfg.compute_type,
        )
    return _MODEL_CACHE[key]


def transcribe(audio_path: Path, video_id: str, cfg: AsrConfig) -> TranscriptionResult:
    model = _load_model(cfg)
    pipe = BatchedInferencePipeline(model=model)

    vad_params = {"min_silence_duration_ms": cfg.vad_min_silence_ms} if cfg.vad_filter else None

    t0 = time.perf_counter()
    iter_segments, info = pipe.transcribe(
        str(audio_path),
        language=cfg.language,
        beam_size=cfg.beam_size,
        batch_size=cfg.batch_size,
        no_speech_threshold=cfg.no_speech_threshold,
        compression_ratio_threshold=cfg.compression_ratio_threshold,
        log_prob_threshold=cfg.log_prob_threshold,
        condition_on_previous_text=cfg.condition_on_previous_text,
        vad_filter=cfg.vad_filter,
        vad_parameters=vad_params,
        word_timestamps=cfg.word_timestamps,
        initial_prompt=cfg.initial_prompt,
        multilingual=cfg.multilingual,
    )

    segments: list[Segment] = []
    for s in iter_segments:
        words = []
        if s.words:
            for w in s.words:
                words.append(Word(start=float(w.start), end=float(w.end), text=w.word, score=float(w.probability)))
        segments.append(Segment(
            id=int(s.id),
            start=float(s.start),
            end=float(s.end),
            text=s.text.strip(),
            avg_logprob=float(s.avg_logprob) if s.avg_logprob is not None else None,
            no_speech_prob=float(s.no_speech_prob) if s.no_speech_prob is not None else None,
            compression_ratio=float(s.compression_ratio) if s.compression_ratio is not None else None,
            language=info.language,
            words=words,
        ))
    elapsed = time.perf_counter() - t0
    audio_duration = float(info.duration)

    return TranscriptionResult(
        video_id=video_id,
        audio_path=str(audio_path),
        audio_duration_s=audio_duration,
        backend="faster-whisper",
        model=cfg.model,
        language=info.language,
        compute_seconds=elapsed,
        rtf=elapsed / audio_duration if audio_duration > 0 else 0.0,
        segments=segments,
        config=cfg.fingerprint(),
    )
