"""Merge ASR words/segments with diarization turns via temporal overlap.

Strategy: for each ASR word (or segment if no words), pick the diarization speaker that
most overlaps with the word's [start, end] interval. If a segment has words, the
segment's speaker is the modal speaker of its words.
"""

from __future__ import annotations

from collections import Counter

from .schema import DiarizationResult, Segment, TranscriptionResult


def _speaker_for_interval(start: float, end: float, turns: list) -> str | None:
    best_overlap = 0.0
    best_speaker: str | None = None
    for t in turns:
        ov = max(0.0, min(end, t.end) - max(start, t.start))
        if ov > best_overlap:
            best_overlap = ov
            best_speaker = t.speaker
    return best_speaker


def assign_speakers(asr: TranscriptionResult, diar: DiarizationResult) -> TranscriptionResult:
    turns = diar.turns
    new_segments: list[Segment] = []
    for seg in asr.segments:
        word_speakers: list[str] = []
        new_words = []
        for w in seg.words:
            sp = _speaker_for_interval(w.start, w.end, turns)
            if sp is not None:
                word_speakers.append(sp)
            new_words.append(w)
        if word_speakers:
            seg_speaker = Counter(word_speakers).most_common(1)[0][0]
        else:
            seg_speaker = _speaker_for_interval(seg.start, seg.end, turns)
        seg.speaker = seg_speaker
        seg.words = new_words
        new_segments.append(seg)
    asr.segments = new_segments
    return asr
