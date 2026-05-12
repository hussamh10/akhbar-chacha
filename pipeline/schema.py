"""Canonical JSON schema for transcription results.

All ASR backends produce TranscriptionResult; downstream stages read/write the same shape
so we can A/B different stacks and reuse formatters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Word:
    start: float
    end: float
    text: str
    score: float | None = None  # confidence / probability


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    language: str | None = None
    words: list[Word] = field(default_factory=list)
    speaker: str | None = None  # populated after diarization merge


@dataclass
class TranscriptionResult:
    video_id: str
    audio_path: str
    audio_duration_s: float
    backend: str          # "faster-whisper" | "whisperx" | ...
    model: str            # e.g. "openai/whisper-large-v3"
    language: str         # forced language ("ur") or detected
    compute_seconds: float
    rtf: float            # compute_seconds / audio_duration_s; lower = faster
    segments: list[Segment] = field(default_factory=list)
    config: dict = field(default_factory=dict)  # serialized decode params

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class DiarizationTurn:
    start: float
    end: float
    speaker: str


@dataclass
class DiarizationResult:
    audio_path: str
    audio_duration_s: float
    model: str
    compute_seconds: float
    rtf: float
    turns: list[DiarizationTurn] = field(default_factory=list)
    num_speakers: int = 0

    def to_dict(self) -> dict:
        return asdict(self)
