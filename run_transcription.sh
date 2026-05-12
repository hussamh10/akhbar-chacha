#!/usr/bin/env bash
# PCSS pipeline — batch transcription runner.
#
# Usage:
#   1. Edit VIDEO_DIRS below to point at your video directory/directories.
#   2. ./run_transcription.sh
#
# Resumable: re-running the same command skips videos whose merged.json already
# exists under work/<video_id>/<RUN_TAG>/. Delete that file (or the dir) to
# force a re-run for a specific video.
#
# Outputs land in (relative to this script):
#   work/<video_id>/<RUN_TAG>/transcript.srt   — SRT with [SPEAKER_xx] tags
#   work/<video_id>/<RUN_TAG>/transcript.csv   — one row per segment
#   work/<video_id>/<RUN_TAG>/merged.json      — canonical JSON (words+speakers)
# Video IDs are taken from the filename stem (e.g. "pggnd0SbM6A.mp4" → "pggnd0SbM6A").

set -euo pipefail

# ============================================================================
# EDIT ME — add or remove directories. The pipeline scans each for *.mp4.
# Videos with the same filename stem across dirs are deduped (first one wins).
# ============================================================================
VIDEO_DIRS=(
  "/data/hussam/projects/mining-yt-client/artemis/videos/@geonews"
  "/data/hussam/projects/mining-yt-client/hydra/videos/@geonews"
  "/data/hussam/projects/mining-yt-client/callisto/videos/@geonews"
)

RUN_TAG="prod"                                   # subdir under work/<video_id>/
GPUS="0,0,1,1"                                   # 2 workers × 2 GPUs = 156× realtime
                                                 #   "0,0"     = 1 GPU, 2 workers (~95×)
                                                 #   "0"       = 1 GPU, 1 worker  (~58×)
                                                 #   "0,0,1,1" = both GPUs, 2 workers each (sweet spot)
BEAM_SIZE=5                                      # validated sweet spot
MAX_SPEAKERS=5                                   # cap pyannote over-segmentation
PATTERN="*.mp4"                                  # which files to pick up
# ============================================================================

REPO="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$REPO/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/batch_${RUN_TAG}_$(date +%Y%m%d_%H%M%S).jsonl"

# Validate dirs and count files per dir
N_TOTAL=0
DIR_ARGS=()
echo "==============================================================="
echo " PCSS transcription"
echo "==============================================================="
for d in "${VIDEO_DIRS[@]}"; do
  if [[ ! -d "$d" ]]; then
    echo "ERROR: not a directory: $d" >&2
    exit 1
  fi
  n=$(find "$d" -maxdepth 1 -name "$PATTERN" 2>/dev/null | wc -l)
  printf "  %5d videos  %s\n" "$n" "$d"
  N_TOTAL=$((N_TOTAL + n))
  DIR_ARGS+=("--video-dir" "$d")
done
echo "  -----"
printf "  %5d total (before dedupe)\n" "$N_TOTAL"
echo
echo " gpus:         $GPUS"
echo " run tag:      $RUN_TAG"
echo " beam size:    $BEAM_SIZE"
echo " max speakers: $MAX_SPEAKERS"
echo " log file:     $LOG_FILE"
echo " outputs:      $REPO/work/<video_id>/$RUN_TAG/"
echo "==============================================================="
echo

exec "$REPO/.venv/bin/python" "$REPO/scripts/batch.py" \
  "${DIR_ARGS[@]}" \
  --pattern "$PATTERN" \
  --gpus "$GPUS" \
  --run-tag "$RUN_TAG" \
  --beam-size "$BEAM_SIZE" \
  --max-speakers "$MAX_SPEAKERS" \
  --log-file "$LOG_FILE"
