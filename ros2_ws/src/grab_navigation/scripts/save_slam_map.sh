#!/usr/bin/env bash
# Copyright 2026 Jenil Bhanderi
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

set -euo pipefail

DEFAULT_OUTPUT="/home/jenil/GRAB-ROBOT/ros2_ws/src/grab_navigation/maps/slam_generated_map"
OUTPUT_PREFIX="${1:-$DEFAULT_OUTPUT}"

mkdir -p "$(dirname "$OUTPUT_PREFIX")"

if ros2 service list 2>/dev/null | grep -qx "/slam_toolbox/save_map"; then
  echo "[save_slam_map] Calling /slam_toolbox/save_map -> ${OUTPUT_PREFIX}"
  ros2 service call /slam_toolbox/save_map slam_toolbox/srv/SaveMap \
    "{name: {data: '${OUTPUT_PREFIX}'}}" || true
fi

echo "[save_slam_map] Running nav2_map_server map_saver_cli -> ${OUTPUT_PREFIX}"
ros2 run nav2_map_server map_saver_cli \
  -f "${OUTPUT_PREFIX}" \
  --ros-args -p map_subscribe_transient_local:=true

if [[ -f "${OUTPUT_PREFIX}.yaml" && -f "${OUTPUT_PREFIX}.pgm" ]]; then
  echo "[save_slam_map] Saved map files:"
  ls -lh "${OUTPUT_PREFIX}.yaml" "${OUTPUT_PREFIX}.pgm"
else
  echo "[save_slam_map] ERROR: Expected output files were not created." >&2
  exit 1
fi
