#!/usr/bin/env bash
set -euo pipefail

# Idempotent Raspberry Pi 4B setup script for Ubuntu 24.04 LTS + ROS 2 Jazzy.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -f /etc/os-release ]] || ! grep -q "24.04" /etc/os-release; then
  echo "Warning: expected Ubuntu 24.04 LTS; continuing anyway." >&2
fi

if [[ ! -f /etc/apt/sources.list.d/ros2.list ]] && [[ ! -f /etc/apt/sources.list.d/ros2.sources ]]; then
  echo "[setup_pi] Configuring ROS 2 Jazzy apt repository..."
  sudo apt-get update
  sudo apt-get install -y software-properties-common curl gnupg lsb-release
  sudo add-apt-repository -y universe
  sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo "$UBUNTU_CODENAME") main" \
    | sudo tee /etc/apt/sources.list.d/ros2.list >/dev/null
fi

echo "[setup_pi] Installing ROS 2 Jazzy and GRAB-ROBOT system dependencies..."
sudo apt-get update
sudo apt-get install -y \
  ros-jazzy-ros-base \
  ros-jazzy-ros2-control \
  ros-jazzy-ros2-controllers \
  ros-jazzy-navigation2 \
  ros-jazzy-nav2-bringup \
  ros-jazzy-slam-toolbox \
  ros-jazzy-rplidar-ros \
  ros-jazzy-camera-ros \
  ros-jazzy-xacro \
  ros-jazzy-robot-state-publisher \
  python3-colcon-common-extensions \
  python3-rosdep \
  python3-opencv \
  python3-numpy \
  python3-pil \
  python3-yaml \
  python3-serial \
  python3-venv

# Optional ZBar backend for stronger multi-QR decoding on tilted/glare shelf frames.
sudo apt-get install -y libzbar0 python3-pyzbar || true

if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then
  sudo rosdep init
fi
rosdep update

if ! id -nG "$USER" | grep -qw "dialout" || ! id -nG "$USER" | grep -qw "video"; then
  sudo usermod -aG dialout,video "$USER"
  echo "[setup_pi] Added $USER to dialout and video groups (re-login required)."
fi

if [[ -f "${SCRIPT_DIR}/99-grab-robot.rules" ]]; then
  sudo cp "${SCRIPT_DIR}/99-grab-robot.rules" /etc/udev/rules.d/99-grab-robot.rules
  sudo udevadm control --reload-rules
  sudo udevadm trigger
fi

if [[ ! -d "${HOME}/rl_env" ]]; then
  echo "[setup_pi] Creating ~/rl_env with --system-site-packages for Phase 2 RL inference..."
  python3 -m venv --system-site-packages "${HOME}/rl_env"
fi
"${HOME}/rl_env/bin/pip" install --upgrade pip onnxruntime

BASHRC_LINE="source /opt/ros/jazzy/setup.bash"
if ! grep -Fxq "${BASHRC_LINE}" "${HOME}/.bashrc"; then
  echo "${BASHRC_LINE}" >> "${HOME}/.bashrc"
fi

echo "[setup_pi] Setup complete."
