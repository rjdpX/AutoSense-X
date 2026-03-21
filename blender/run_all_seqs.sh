#!/usr/bin/env bash
set -euo pipefail

# Run Blender rendering for all sequences.
# Usage: ./blender/run_all_seqs.sh scene_data outputs

SCENE_ROOT=${1:-scene_data}
OUT_ROOT=${2:-outputs}

for seq_dir in "${SCENE_ROOT}"/seq*; do
  seq_name=$(basename "${seq_dir}")
  out_dir="${OUT_ROOT}/${seq_name}"
  blender --background --python blender/render_scene.py -- --scene_dir "${seq_dir}" --output_dir "${out_dir}"
  ffmpeg -framerate 30 -i "${out_dir}/frame_%04d.png" -c:v libx264 -pix_fmt yuv420p "${OUT_ROOT}/OutputVisualizationVideo${seq_name^}.mp4"
done
