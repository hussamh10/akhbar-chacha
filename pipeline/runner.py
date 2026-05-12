"""End-to-end pipeline orchestrator with per-stage caching.

Stages: audio extract → ASR → diarize → merge speakers → format outputs.
Each stage writes a JSON file under work/<video_id>/. Re-runs skip stages with
existing outputs unless --force is used. The whole point of this is to make a
2000-video batch resumable: if diarization OOMs on video 1742, we can fix and
restart without redoing the prior 1741.
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass
from pathlib import Path

from . import audio as audio_stage
from . import diarize as diarize_stage
from . import format as format_stage
from . import merge as merge_stage
from .asr import AsrConfig, transcribe
from .diarize import DiarizeConfig
from .schema import DiarizationResult, DiarizationTurn, Segment, TranscriptionResult, Word


@dataclass
class RunPaths:
    audio_wav: Path
    asr_json: Path
    diar_json: Path
    merged_json: Path
    srt: Path
    csv: Path

    @classmethod
    def for_video(cls, work_dir: Path, video_id: str, run_tag: str) -> "RunPaths":
        base = work_dir / video_id
        run_base = base / run_tag
        return cls(
            audio_wav=base / "audio.wav",
            asr_json=run_base / "asr.json",
            diar_json=base / "diarization.json",
            merged_json=run_base / "merged.json",
            srt=run_base / "transcript.srt",
            csv=run_base / "transcript.csv",
        )


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if dataclasses.is_dataclass(obj):
        obj = obj.to_dict() if hasattr(obj, "to_dict") else dataclasses.asdict(obj)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _result_from_dict(d: dict) -> TranscriptionResult:
    segs = [Segment(
        id=s["id"], start=s["start"], end=s["end"], text=s["text"],
        avg_logprob=s.get("avg_logprob"), no_speech_prob=s.get("no_speech_prob"),
        compression_ratio=s.get("compression_ratio"), language=s.get("language"),
        words=[Word(**w) for w in s.get("words", [])],
        speaker=s.get("speaker"),
    ) for s in d.get("segments", [])]
    return TranscriptionResult(
        video_id=d["video_id"], audio_path=d["audio_path"],
        audio_duration_s=d["audio_duration_s"], backend=d["backend"], model=d["model"],
        language=d["language"], compute_seconds=d["compute_seconds"], rtf=d["rtf"],
        segments=segs, config=d.get("config", {}),
    )


def _diar_from_dict(d: dict) -> DiarizationResult:
    return DiarizationResult(
        audio_path=d["audio_path"], audio_duration_s=d["audio_duration_s"],
        model=d["model"], compute_seconds=d["compute_seconds"], rtf=d["rtf"],
        turns=[DiarizationTurn(**t) for t in d.get("turns", [])],
        num_speakers=d.get("num_speakers", 0),
    )


def run(
    src_video: Path,
    video_id: str,
    work_dir: Path,
    asr_cfg: AsrConfig,
    diar_cfg: DiarizeConfig | None,
    run_tag: str = "default",
    force_audio: bool = False,
    force_asr: bool = False,
    force_diar: bool = False,
) -> dict:
    """Run the full pipeline for a single video. Returns a small status dict."""
    paths = RunPaths.for_video(work_dir, video_id, run_tag)
    status: dict = {"video_id": video_id, "run_tag": run_tag, "stages": {}}
    t_pipeline = time.perf_counter()

    # 1. Audio extraction
    t0 = time.perf_counter()
    info = audio_stage.extract(src_video, paths.audio_wav, force=force_audio)
    status["stages"]["audio"] = {"seconds": time.perf_counter() - t0, "has_audio": info.has_audio}
    if not info.has_audio:
        status["skipped"] = "no_audio_stream"
        return status
    status["audio_duration_s"] = info.duration_s

    # 2. ASR
    if paths.asr_json.exists() and not force_asr:
        asr = _result_from_dict(_read_json(paths.asr_json))
        status["stages"]["asr"] = {"seconds": 0.0, "rtf": asr.rtf, "cached": True}
    else:
        t0 = time.perf_counter()
        asr = transcribe(paths.audio_wav, video_id=video_id, cfg=asr_cfg)
        _write_json(asr, paths.asr_json)
        status["stages"]["asr"] = {"seconds": time.perf_counter() - t0, "rtf": asr.rtf, "cached": False}

    # 3. Diarization (optional)
    if diar_cfg is not None:
        if paths.diar_json.exists() and not force_diar:
            diar = _diar_from_dict(_read_json(paths.diar_json))
            status["stages"]["diarize"] = {"seconds": 0.0, "rtf": diar.rtf, "cached": True}
        else:
            t0 = time.perf_counter()
            diar = diarize_stage.diarize(paths.audio_wav, diar_cfg)
            _write_json(diar, paths.diar_json)
            status["stages"]["diarize"] = {
                "seconds": time.perf_counter() - t0,
                "rtf": diar.rtf,
                "num_speakers": diar.num_speakers,
                "cached": False,
            }
        # 4. Merge speakers into ASR result
        merged = merge_stage.assign_speakers(asr, diar)
    else:
        merged = asr

    _write_json(merged, paths.merged_json)
    format_stage.to_srt(merged, paths.srt)
    format_stage.to_csv(merged, paths.csv)

    status["total_seconds"] = time.perf_counter() - t_pipeline
    status["overall_rtf"] = status["total_seconds"] / info.duration_s if info.duration_s > 0 else 0.0
    return status
