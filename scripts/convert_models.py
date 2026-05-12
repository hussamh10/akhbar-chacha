#!/usr/bin/env python
"""Convert HuggingFace Whisper checkpoints to CTranslate2 format for faster-whisper.

We pre-convert non-Systran models (e.g. kingabzpro Urdu fine-tunes) once so the A/B
harness can use them through the same faster-whisper code path as the official models.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

# Pretty-name → HF id. Output dir derived from pretty-name.
TARGETS = {
    "kingabzpro-urdu":       "kingabzpro/whisper-large-v3-urdu",
    "kingabzpro-urdu-turbo": "kingabzpro/whisper-large-v3-turbo-urdu",
}


def convert(pretty_name: str, hf_id: str, quantization: str = "float16", force: bool = False) -> Path:
    out_dir = MODELS_DIR / pretty_name
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists() and not force:
        print(f"[skip] {pretty_name}: already exists at {out_dir}")
        return out_dir

    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import HfApi

    # Some fine-tunes ship without tokenizer.json (they expect base Whisper tokenizer);
    # only ask for files that actually exist in the repo.
    api = HfApi()
    repo_files = set(api.list_repo_files(hf_id))
    optional = ["tokenizer.json", "preprocessor_config.json", "generation_config.json", "tokenizer_config.json"]
    copy_files = [f for f in optional if f in repo_files]

    print(f"[convert] {hf_id} -> {out_dir} ({quantization}) [copy: {copy_files}]")
    converter = TransformersConverter(hf_id, copy_files=copy_files)
    converter.convert(str(out_dir), quantization=quantization, force=force)
    return out_dir


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=list(TARGETS) + ["all"], default="all")
    p.add_argument("--quantization", default="float16")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    targets = TARGETS.items() if args.target == "all" else [(args.target, TARGETS[args.target])]
    for name, hf_id in targets:
        try:
            convert(name, hf_id, quantization=args.quantization, force=args.force)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {name}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
