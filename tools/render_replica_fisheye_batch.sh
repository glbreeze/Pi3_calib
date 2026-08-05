#!/usr/bin/env bash
# Batch-render fisheye RGB-D for Replica scenes along NICE-SLAM trajectories.
# Usage: bash tools/render_replica_fisheye_batch.sh [scene ...]
# Scene names use NICE-SLAM naming (room0, office3, ...); default: first 4 scenes.
set -e

cd "$(dirname "$0")/.."
PY=/home/asus/miniconda3/envs/habitat/bin/python
OUT_ROOT=data/replica_fisheye

SCENES=("$@")
[ ${#SCENES[@]} -eq 0 ] && SCENES=(room0 room1 room2 office0)

for scene in "${SCENES[@]}"; do
  mesh_scene=$(echo "$scene" | sed -E 's/(room|office)([0-9])/\1_\2/')  # room0 -> room_0
  echo "=== [$scene] -> $OUT_ROOT/$scene (mesh: $mesh_scene) ==="
  $PY tools/render_replica_fisheye.py \
      --scene_dir "data/replica_v1/$mesh_scene" \
      --traj "data/Replica/$scene/traj.txt" \
      --out "$OUT_ROOT/$scene"
done

echo "=== BATCH DONE ==="
du -sh "$OUT_ROOT"/*
