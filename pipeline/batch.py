"""Multi-GPU batch processor for transcribing many videos.

Spawns one worker process per GPU. Each worker loads the ASR + diarization models
once and pulls videos off a shared queue. Per-video status is written to a JSONL
log so progress is observable and the run is resumable.

Resumability comes from the runner's per-stage caching: re-running on the same
work_dir skips videos whose stages already produced outputs.
"""

from __future__ import annotations

import dataclasses
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path


# We can't import torch at module level here because workers manipulate CUDA_VISIBLE_DEVICES
# before importing torch — that has to happen inside worker_main() with spawn start method.


@dataclass
class BatchJob:
    video_path: str
    video_id: str


@dataclass
class WorkerOptions:
    gpu_index: int
    work_dir: str
    run_tag: str
    asr_kwargs: dict
    diar_kwargs: dict | None  # None to skip diarization


def _is_finished(work_dir: Path, video_id: str, run_tag: str) -> bool:
    """A run is 'finished' if its merged JSON exists. The runner overwrites
    merged.json on completion."""
    return (work_dir / video_id / run_tag / "merged.json").exists()


def worker_main(opts: WorkerOptions, in_q: "mp.Queue", out_q: "mp.Queue") -> None:
    """One worker process: load models once, drain the queue."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(opts.gpu_index)
    # Now the worker only sees one GPU as device 0; this isolates VRAM and avoids
    # cross-worker collisions when faster-whisper / pyannote allocate tensors.

    REPO_ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(REPO_ROOT))

    from pipeline.asr import AsrConfig
    from pipeline.diarize import DiarizeConfig
    from pipeline.runner import run

    asr_cfg = AsrConfig(**opts.asr_kwargs, device_index=0)
    diar_cfg = DiarizeConfig(**opts.diar_kwargs, device_index=0) if opts.diar_kwargs is not None else None
    work_dir = Path(opts.work_dir)

    while True:
        job = in_q.get()
        if job is None:
            break
        t0 = time.perf_counter()
        try:
            status = run(
                src_video=Path(job.video_path),
                video_id=job.video_id,
                work_dir=work_dir,
                asr_cfg=asr_cfg,
                diar_cfg=diar_cfg,
                run_tag=opts.run_tag,
            )
            status["ok"] = True
        except Exception as e:  # noqa: BLE001
            import traceback
            status = {
                "video_id": job.video_id,
                "ok": False,
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
        status["wall_seconds"] = time.perf_counter() - t0
        status["worker_gpu"] = opts.gpu_index
        out_q.put(status)


def run_batch(
    videos: list[Path],
    work_dir: Path,
    log_file: Path,
    asr_kwargs: dict,
    diar_kwargs: dict | None,
    run_tag: str = "default",
    gpus: list[int] | None = None,
    skip_finished: bool = True,
) -> dict:
    """Process a list of videos across one worker per GPU. Blocks until all done."""
    gpus = gpus or [0]
    work_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    if skip_finished:
        before = len(videos)
        videos = [v for v in videos if not _is_finished(work_dir, v.stem, run_tag)]
        skipped = before - len(videos)
    else:
        skipped = 0

    if not videos:
        print("[batch] nothing to do (all already finished or no inputs)")
        return {"total": 0, "ok": 0, "fail": 0, "skipped_finished": skipped}

    # spawn so workers get fresh CUDA contexts
    ctx = mp.get_context("spawn")
    in_q: mp.Queue = ctx.Queue()
    out_q: mp.Queue = ctx.Queue()

    procs = []
    for gpu in gpus:
        opts = WorkerOptions(
            gpu_index=gpu, work_dir=str(work_dir), run_tag=run_tag,
            asr_kwargs=asr_kwargs, diar_kwargs=diar_kwargs,
        )
        p = ctx.Process(target=worker_main, args=(opts, in_q, out_q), daemon=False)
        p.start()
        procs.append(p)

    for v in videos:
        in_q.put(BatchJob(video_path=str(v), video_id=v.stem))
    for _ in procs:
        in_q.put(None)  # poison pills

    n_done = 0
    n_ok = 0
    n_fail = 0
    t_start = time.perf_counter()
    sum_audio = 0.0
    with log_file.open("a", encoding="utf-8") as logf:
        while n_done < len(videos):
            status = out_q.get()
            logf.write(json.dumps(status, ensure_ascii=False) + "\n")
            logf.flush()
            n_done += 1
            if status.get("ok"):
                n_ok += 1
                sum_audio += status.get("audio_duration_s", 0.0) or 0.0
            else:
                n_fail += 1
            elapsed = time.perf_counter() - t_start
            eta_s = (elapsed / n_done) * (len(videos) - n_done)
            print(
                f"[batch] {n_done}/{len(videos)} "
                f"ok={n_ok} fail={n_fail} "
                f"elapsed={elapsed:.1f}s eta={eta_s:.1f}s "
                f"(last: {status.get('video_id')} "
                f"{'OK' if status.get('ok') else 'FAIL'} "
                f"{status.get('wall_seconds', 0):.1f}s)"
            )

    for p in procs:
        p.join()

    total_wall = time.perf_counter() - t_start
    summary = {
        "total": len(videos),
        "ok": n_ok,
        "fail": n_fail,
        "skipped_finished": skipped,
        "wall_seconds": total_wall,
        "sum_audio_seconds": sum_audio,
        "throughput_xRT": (sum_audio / total_wall) if total_wall > 0 else 0.0,
        "gpus": gpus,
    }
    print(f"[batch] done: {summary}")
    return summary
