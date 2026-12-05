#!/usr/bin/env bash
set -euo pipefail

# One-command Raspberry Pi 4B / bench demo launcher for GRAB-ROBOT.
# Usage: ./start_demo.sh <mock|teleop|slam|nav|start-mission|abort|reset|status> [extra ros2 args...]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WS_SETUP="${REPO_ROOT}/ros2_ws/install/setup.bash"

usage() {
  cat <<'EOF'
Usage: ./start_demo.sh <command> [extra launch args...]

Commands:
  mock           Launch mock hardware bringup + QR decoder + dry-run mission manager
  teleop         Launch real hardware + LiDAR ready for teleop_twist_keyboard (stamped)
  slam           Launch pi_navigation.launch.py in SLAM mapping mode
  nav            Launch pi_navigation.launch.py in AMCL Nav2 mode with mission manager
  start-mission  Call /grab/start_mission service
  abort          Call /grab/abort_mission service (immediate SAFE_STOP + zero cmd_vel)
  reset          Call /grab/reset_mission service (COMPLETED/SAFE_STOP -> IDLE)
  status         Print one /grab/mission_state snapshot
EOF
}

source_ros() {
  set +u
  if [[ -f /opt/ros/jazzy/setup.bash ]]; then
    # shellcheck disable=SC1091
    source /opt/ros/jazzy/setup.bash
  elif [[ -f /opt/ros/lyrical/setup.bash ]]; then
    # shellcheck disable=SC1091
    source /opt/ros/lyrical/setup.bash
  else
    echo "Error: neither /opt/ros/jazzy nor /opt/ros/lyrical found." >&2
    exit 1
  fi

  if [[ -f "${WS_SETUP}" ]]; then
    # shellcheck disable=SC1090
    source "${WS_SETUP}"
  else
    echo "Error: workspace overlay not built at ${WS_SETUP}." >&2
    exit 1
  fi
  set -u
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

CMD="$1"
shift

case "${CMD}" in
  -h|--help|help)
    usage
    exit 0
    ;;
  mock)
    source_ros
    exec ros2 launch grab_bringup robot_bringup.launch.py \
      use_mock_hardware:=true \
      use_lidar:=false \
      use_camera:=false \
      use_qr_decoder:=true \
      use_mission_manager:=true \
      dry_run_mode:=true \
      "$@"
    ;;
  teleop)
    source_ros
    echo "[start_demo] Starting real hardware + LiDAR. In a second terminal run:"
    echo "  ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p stamped:=true -p frame_id:=base_footprint"
    exec ros2 launch grab_bringup robot_bringup.launch.py \
      use_mock_hardware:=false \
      use_lidar:=true \
      use_camera:=false \
      use_qr_decoder:=false \
      use_mission_manager:=false \
      "$@"
    ;;
  slam)
    source_ros
    exec ros2 launch grab_bringup pi_navigation.launch.py \
      mode:=slam \
      use_camera:=false \
      use_mission_manager:=false \
      "$@"
    ;;
  nav)
    source_ros
    exec ros2 launch grab_bringup pi_navigation.launch.py \
      mode:=nav \
      use_camera:=true \
      use_qr_decoder:=true \
      use_mission_manager:=true \
      "$@"
    ;;
  start-mission)
    source_ros
    exec ros2 service call /grab/start_mission std_srvs/srv/Trigger "{}"
    ;;
  abort)
    source_ros
    exec ros2 service call /grab/abort_mission std_srvs/srv/Trigger "{}"
    ;;
  reset)
    source_ros
    exec ros2 service call /grab/reset_mission std_srvs/srv/Trigger "{}"
    ;;
  status)
    source_ros
    exec ros2 topic echo --once /grab/mission_state
    ;;
  *)
    echo "Unknown command: ${CMD}" >&2
    usage
    exit 1
    ;;
esac
