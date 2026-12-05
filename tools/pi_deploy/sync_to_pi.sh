#!/usr/bin/env bash
set -euo pipefail

# Sync GRAB-ROBOT workspace to Raspberry Pi 4B and build real-robot ROS 2 packages.
# Usage: ./sync_to_pi.sh [user@pi-host] [remote_repo_dir]

PI_HOST="${1:-${PI_HOST:-}}"
REMOTE_DIR="${2:-${REMOTE_DIR:-~/GRAB-ROBOT}}"

if [[ -z "${PI_HOST}" ]]; then
  echo "Usage: $0 <user@pi-host> [remote_repo_dir]" >&2
  echo "Or set PI_HOST environment variable." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "[sync_to_pi] Syncing ${REPO_ROOT} -> ${PI_HOST}:${REMOTE_DIR} ..."
rsync -avz --delete \
  --exclude='ros2_ws/build' \
  --exclude='ros2_ws/install' \
  --exclude='ros2_ws/log' \
  --exclude='**/__pycache__' \
  "${REPO_ROOT}/" "${PI_HOST}:${REMOTE_DIR}/"

echo "[sync_to_pi] Building workspace on ${PI_HOST} (skipping grab_simulation)..."
ssh "${PI_HOST}" "set -eo pipefail; source /opt/ros/jazzy/setup.bash; cd ${REMOTE_DIR}/ros2_ws && colcon build --packages-skip grab_simulation --symlink-install"

echo "[sync_to_pi] Done."
