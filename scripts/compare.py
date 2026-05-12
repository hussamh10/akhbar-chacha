#!/usr/bin/env python
"""A/B compare ASR stacks across a test set of videos.

Each (stack, video) pair runs the audio + ASR stages and writes outputs to
work/<video_id>/<stack_name>/. Diarization is shared across stacks and
optional (default off — we're comparing ASR quality + speed, not diarization).

After all runs, a markdown report is written summarizing throughput and per-segment
quality proxies (avg_logprob, no_speech_prob, compression_ratio outliers).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.asr import AsrConfig
from pipeline.diarize import DiarizeConfig
from pipeline.runner import run

MODELS_DIR = REPO_ROOT / "models"

# News-style code-switched seed prompt — biases Whisper to keep technical English in
# Latin-ish form and primes Pakistani news vocabulary. Kept short (~150 chars).
URDU_NEWS_PROMPT = (
    "خبریں: وزیراعظم نے کہا کہ economy ابھی recover کر رہی ہے۔ "
    "Geo News کے نمائندے نے بتایا کہ judicial inquiry کا اعلان کیا گیا ہے۔"
)


def stacks() -> dict[str, AsrConfig]:
    """Configs to compare. Add/remove by editing this dict."""
    base = dict(
        device="cuda", device_index=0, compute_type="float16",
        language="ur", batch_size=16, vad_filter=True, word_timestamps=True,
        beam_size=1, condition_on_previous_text=False,
    )
    return {
        # 1. Default (research-recommended) baseline.
        "fw-v3-base":    AsrConfig(model="large-v3", **base),
        # 2. Same baseline but seeded with Pakistani-news code-switched prompt.
        "fw-v3-prompt":  AsrConfig(model="large-v3", initial_prompt=URDU_NEWS_PROMPT, **base),
        # 3. Beam=5 to test research's "beam=1 is better for Urdu" claim.
        "fw-v3-beam5":   AsrConfig(model="large-v3", **{**base, "beam_size": 5}),
        # 4. condition_on_previous_text=True to confirm we want it off.
        "fw-v3-cond":    AsrConfig(model="large-v3", **{**base, "condition_on_previous_text": True}),
        # 5. Turbo backbone — speed test; research says quality regression on Urdu.
        "fw-turbo":      AsrConfig(model="large-v3-turbo", **base),
        # 6. Common-Voice-fine-tuned Urdu model (CT2-converted by scripts/convert_models.py).
        "fw-cv-urdu":    AsrConfig(model=str(MODELS_DIR / "kingabzpro-urdu"), **base),
        # 7. CV-fine-tuned turbo.
        "fw-cv-urdu-turbo": AsrConfig(
            model=str(MODELS_DIR / "kingabzpro-urdu-turbo"), **base,
        ),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--video", action="append", default=[], type=Path,
                   help="Video file(s) to test on. Repeat the flag for multiple.")
    p.add_argument("--video-dir", type=Path, default=None,
                   help="If set, run on all .mp4 in this directory.")
    p.add_argument("--work-dir", type=Path, default=REPO_ROOT / "work")
    p.add_argument("--report", type=Path, default=REPO_ROOT / "eval" / "compare_report.md")
    p.add_argument("--stack", action="append", default=[],
                   help="Restrict to specific stack name(s). Default: all.")
    p.add_argument("--diarize", action="store_true",
                   help="Also run diarization (slower). Default: off.")
    p.add_argument("--skip-cached", action="store_true",
                   help="Skip a (video,stack) if asr.json already exists.")
    return p.parse_args()


def select_videos(args: argparse.Namespace) -> list[Path]:
    videos: list[Path] = list(args.video)
    if args.video_dir:
        videos.extend(sorted(args.video_dir.glob("*.mp4")))
    out = []
    for v in videos:
        if not v.exists():
            print(f"[warn] missing: {v}", file=sys.stderr)
            continue
        out.append(v)
    return out


def run_one(stack_name: str, cfg: AsrConfig, video: Path, work_dir: Path,
            diar_cfg: DiarizeConfig | None, skip_cached: bool) -> dict:
    video_id = video.stem
    asr_json = work_dir / video_id / stack_name / "asr.json"
    if skip_cached and asr_json.exists():
        d = json.loads(asr_json.read_text(encoding="utf-8"))
        return {
            "video_id": video_id, "stack": stack_name, "ok": True, "cached": True,
            "rtf": d.get("rtf"), "compute_seconds": d.get("compute_seconds"),
            "audio_duration_s": d.get("audio_duration_s"),
            "num_segments": len(d.get("segments", [])),
        }
    try:
        status = run(
            src_video=video, video_id=video_id, work_dir=work_dir,
            asr_cfg=cfg, diar_cfg=diar_cfg, run_tag=stack_name,
        )
        # Reload asr.json to grab final stats
        d = json.loads((work_dir / video_id / stack_name / "asr.json").read_text(encoding="utf-8"))
        return {
            "video_id": video_id, "stack": stack_name, "ok": True, "cached": False,
            "rtf": d["rtf"], "compute_seconds": d["compute_seconds"],
            "audio_duration_s": d["audio_duration_s"],
            "num_segments": len(d["segments"]),
            "status": status,
        }
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return {"video_id": video_id, "stack": stack_name, "ok": False, "error": str(e)}


def quality_stats(asr_json: Path) -> dict:
    d = json.loads(asr_json.read_text(encoding="utf-8"))
    segs = d.get("segments", [])
    if not segs:
        return {"n": 0}
    avg_lp = [s["avg_logprob"] for s in segs if s.get("avg_logprob") is not None]
    no_sp = [s["no_speech_prob"] for s in segs if s.get("no_speech_prob") is not None]
    cr = [s["compression_ratio"] for s in segs if s.get("compression_ratio") is not None]
    n_text = sum(len(s["text"]) for s in segs)
    return {
        "n_segments": len(segs),
        "n_chars": n_text,
        "avg_logprob_mean": sum(avg_lp) / len(avg_lp) if avg_lp else None,
        "avg_logprob_min": min(avg_lp) if avg_lp else None,
        "no_speech_prob_mean": sum(no_sp) / len(no_sp) if no_sp else None,
        "compression_ratio_max": max(cr) if cr else None,
        "n_high_compression": sum(1 for x in cr if x > 2.4),
        "n_low_logprob": sum(1 for x in avg_lp if x < -1.0),
    }


def write_report(results: list[dict], work_dir: Path, report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# ASR Stack Comparison\n"]

    by_video: dict[str, list[dict]] = {}
    for r in results:
        by_video.setdefault(r["video_id"], []).append(r)

    # Throughput summary
    lines.append("## Throughput\n")
    lines.append("| video | duration | stack | RTF | compute_s | segments |")
    lines.append("|---|---:|---|---:|---:|---:|")
    for vid in sorted(by_video):
        for r in sorted(by_video[vid], key=lambda x: x["stack"]):
            if not r.get("ok"):
                lines.append(f"| {vid} | — | {r['stack']} | ERROR | — | — |")
                continue
            lines.append(
                f"| {vid} | {r['audio_duration_s']:.1f}s | {r['stack']} | "
                f"{r['rtf']:.4f} | {r['compute_seconds']:.2f} | {r['num_segments']} |"
            )

    # Quality proxies
    lines.append("\n## Quality proxies (avg_logprob, no_speech_prob, compression_ratio)\n")
    lines.append("| video | stack | mean_logprob | min_logprob | mean_no_speech | max_cr | #low_lp | #high_cr | chars |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for vid in sorted(by_video):
        for r in sorted(by_video[vid], key=lambda x: x["stack"]):
            if not r.get("ok"):
                continue
            asr_json = work_dir / vid / r["stack"] / "asr.json"
            if not asr_json.exists():
                continue
            q = quality_stats(asr_json)
            mlp = f"{q['avg_logprob_mean']:.3f}" if q.get('avg_logprob_mean') is not None else "—"
            minlp = f"{q['avg_logprob_min']:.3f}" if q.get('avg_logprob_min') is not None else "—"
            mnsp = f"{q['no_speech_prob_mean']:.3f}" if q.get('no_speech_prob_mean') is not None else "—"
            mcr = f"{q['compression_ratio_max']:.2f}" if q.get('compression_ratio_max') is not None else "—"
            lines.append(
                f"| {vid} | {r['stack']} | {mlp} | {minlp} | {mnsp} | "
                f"{mcr} | {q.get('n_low_logprob', 0)} | {q.get('n_high_compression', 0)} | {q.get('n_chars', 0)} |"
            )

    # First-segment sample text per stack (qualitative spot-check)
    lines.append("\n## First-segment sample (eyeball check)\n")
    for vid in sorted(by_video):
        lines.append(f"\n### {vid}\n")
        for r in sorted(by_video[vid], key=lambda x: x["stack"]):
            if not r.get("ok"):
                continue
            asr_json = work_dir / vid / r["stack"] / "asr.json"
            if not asr_json.exists():
                continue
            d = json.loads(asr_json.read_text(encoding="utf-8"))
            first = d["segments"][0]["text"] if d["segments"] else ""
            lines.append(f"- **{r['stack']}** ({d['audio_duration_s']:.0f}s, RTF {d['rtf']:.4f}): {first[:300]}")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] {report_path}")


def main() -> int:
    args = parse_args()
    videos = select_videos(args)
    if not videos:
        print("no videos to compare", file=sys.stderr)
        return 2

    all_stacks = stacks()
    selected = {k: v for k, v in all_stacks.items() if not args.stack or k in args.stack}
    if not selected:
        print(f"no stacks match {args.stack}; available: {list(all_stacks)}", file=sys.stderr)
        return 2

    diar_cfg = DiarizeConfig() if args.diarize else None

    results: list[dict] = []
    for stack_name, cfg in selected.items():
        for v in videos:
            print(f"[run] {stack_name} on {v.name}")
            t0 = time.perf_counter()
            r = run_one(stack_name, cfg, v, args.work_dir, diar_cfg, args.skip_cached)
            r["wall_seconds"] = time.perf_counter() - t0
            results.append(r)
            ok = "ok" if r.get("ok") else "FAIL"
            extra = f"RTF={r.get('rtf'):.4f}" if r.get("rtf") is not None else ""
            print(f"      -> {ok} {extra} ({r['wall_seconds']:.1f}s wall)")

    write_report(results, args.work_dir, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
