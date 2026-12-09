// Copyright 2026 Jenil Bhanderi
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "grab_hardware/grab_system_hardware.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"

namespace grab_hardware
{

namespace
{

const rclcpp::Logger kLogger = rclcpp::get_logger("GrabSystemHardware");

bool parse_bool_param(const std::string & value, bool & out)
{
  if (value == "true" || value == "True" || value == "TRUE" || value == "1") {
    out = true;
    return true;
  }
  if (value == "false" || value == "False" || value == "FALSE" || value == "0") {
    out = false;
    return true;
  }
  return false;
}

bool has_suffix(const std::string & value, const std::string & suffix)
{
  return value.size() >= suffix.size() &&
         value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool has_interface(
  const std::vector<hardware_interface::InterfaceInfo> & interfaces,
  const std::string & expected_name)
{
  for (const auto & iface : interfaces) {
    if (iface.name == expected_name) {
      return true;
    }
  }
  return false;
}

double sanitize_finite(double value, double fallback = 0.0)
{
  return std::isfinite(value) ? value : fallback;
}

}  // namespace

GrabSystemHardware::~GrabSystemHardware()
{
  stop_vacuum_bridge();
}

#if defined(GRAB_HW_USE_INTERFACE_PARAMS) && GRAB_HW_USE_INTERFACE_PARAMS
hardware_interface::CallbackReturn GrabSystemHardware::on_init(
  const hardware_interface::HardwareComponentInterfaceParams & params)
{
  if (
    hardware_interface::SystemInterface::on_init(params) !=
    hardware_interface::CallbackReturn::SUCCESS)
  {
    return hardware_interface::CallbackReturn::ERROR;
  }
  return init_from_hardware_info();
}
#else
hardware_interface::CallbackReturn GrabSystemHardware::on_init(
  const hardware_interface::HardwareInfo & info)
{
  if (
    hardware_interface::SystemInterface::on_init(info) !=
    hardware_interface::CallbackReturn::SUCCESS)
  {
    return hardware_interface::CallbackReturn::ERROR;
  }
  return init_from_hardware_info();
}
#endif

hardware_interface::CallbackReturn GrabSystemHardware::init_from_hardware_info()
{
  const auto & params = info_.hardware_parameters;

  if (auto it = params.find("use_mock_hardware"); it != params.end()) {
    if (!parse_bool_param(it->second, use_mock_hardware_)) {
      RCLCPP_ERROR(kLogger, "Invalid use_mock_hardware parameter '%s'", it->second.c_str());
      return hardware_interface::CallbackReturn::ERROR;
    }
  }

  if (auto it = params.find("serial_port"); it != params.end() && !it->second.empty()) {
    serial_port_ = it->second;
  }

  try {
    if (auto it = params.find("baud_rate"); it != params.end() && !it->second.empty()) {
      baud_rate_ = std::stoi(it->second);
    }
    if (auto it = params.find("command_rate_hz"); it != params.end() && !it->second.empty()) {
      command_rate_hz_ = std::stod(it->second);
    }
    if (auto it = params.find("max_wheel_rpm"); it != params.end() && !it->second.empty()) {
      max_wheel_rpm_ = std::stoi(it->second);
    }
    if (
      auto it = params.find("keepalive_period_sec");
      it != params.end() && !it->second.empty())
    {
      keepalive_period_sec_ = std::stod(it->second);
    }
    if (
      auto it = params.find("encoder_timeout_sec");
      it != params.end() && !it->second.empty())
    {
      encoder_timeout_sec_ = std::stod(it->second);
    }
  } catch (const std::exception & ex) {
    RCLCPP_ERROR(kLogger, "Failed to parse numeric hardware parameter: %s", ex.what());
    return hardware_interface::CallbackReturn::ERROR;
  }

  if (baud_rate_ <= 0 || !std::isfinite(command_rate_hz_) || command_rate_hz_ <= 0.0 ||
    max_wheel_rpm_ <= 0 || !std::isfinite(keepalive_period_sec_) ||
    keepalive_period_sec_ <= 0.0 || !std::isfinite(encoder_timeout_sec_) ||
    encoder_timeout_sec_ <= 0.0)
  {
    RCLCPP_ERROR(kLogger, "Hardware parameters must be strictly positive");
    return hardware_interface::CallbackReturn::ERROR;
  }
  keepalive_period_sec_ = std::min(keepalive_period_sec_, 0.45);

  left_wheel_ = WheelState{};
  right_wheel_ = WheelState{};
  manipulator_joints_.clear();

  for (const auto & joint : info_.joints) {
    if (!has_interface(joint.state_interfaces, hardware_interface::HW_IF_POSITION) ||
      !has_interface(joint.state_interfaces, hardware_interface::HW_IF_VELOCITY))
    {
      RCLCPP_ERROR(
        kLogger,
        "Joint '%s' must declare both 'position' and 'velocity' state interfaces",
        joint.name.c_str());
      return hardware_interface::CallbackReturn::ERROR;
    }

    if (has_suffix(joint.name, "left_wheel_joint")) {
      if (!has_interface(joint.command_interfaces, hardware_interface::HW_IF_VELOCITY)) {
        RCLCPP_ERROR(
          kLogger,
          "Left wheel joint '%s' must declare a 'velocity' command interface",
          joint.name.c_str());
        return hardware_interface::CallbackReturn::ERROR;
      }
      left_wheel_.joint_name = joint.name;
    } else if (has_suffix(joint.name, "right_wheel_joint")) {
      if (!has_interface(joint.command_interfaces, hardware_interface::HW_IF_VELOCITY)) {
        RCLCPP_ERROR(
          kLogger,
          "Right wheel joint '%s' must declare a 'velocity' command interface",
          joint.name.c_str());
        return hardware_interface::CallbackReturn::ERROR;
      }
      right_wheel_.joint_name = joint.name;
    } else {
      if (!has_interface(joint.command_interfaces, hardware_interface::HW_IF_POSITION)) {
        RCLCPP_ERROR(
          kLogger,
          "Manipulator joint '%s' must declare a 'position' command interface",
          joint.name.c_str());
        return hardware_interface::CallbackReturn::ERROR;
      }
      ManipulatorJointState manip;
      manip.joint_name = joint.name;
      manip.cmd_type = classify_manipulator_joint(joint.name);
      manipulator_joints_.push_back(manip);
    }
  }

  if (left_wheel_.joint_name.empty() || right_wheel_.joint_name.empty()) {
    RCLCPP_ERROR(kLogger, "Both left_wheel_joint and right_wheel_joint must be configured");
    return hardware_interface::CallbackReturn::ERROR;
  }

  RCLCPP_INFO(
    kLogger,
    "Initialized GrabSystemHardware (mock=%s, port=%s, baud=%d, rate=%.1f Hz, max_rpm=%d)",
    use_mock_hardware_ ? "true" : "false",
    serial_port_.c_str(),
    baud_rate_,
    command_rate_hz_,
    max_wheel_rpm_);
  return hardware_interface::CallbackReturn::SUCCESS;
}

#if !(defined(GRAB_HW_USE_MANAGED_INTERFACES) && GRAB_HW_USE_MANAGED_INTERFACES)
std::vector<hardware_interface::StateInterface> GrabSystemHardware::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> state_interfaces;
  state_interfaces.emplace_back(
    left_wheel_.joint_name, hardware_interface::HW_IF_POSITION, &left_wheel_.position);
  state_interfaces.emplace_back(
    left_wheel_.joint_name, hardware_interface::HW_IF_VELOCITY, &left_wheel_.velocity);
  state_interfaces.emplace_back(
    right_wheel_.joint_name, hardware_interface::HW_IF_POSITION, &right_wheel_.position);
  state_interfaces.emplace_back(
    right_wheel_.joint_name, hardware_interface::HW_IF_VELOCITY, &right_wheel_.velocity);
  for (auto & joint : manipulator_joints_) {
    state_interfaces.emplace_back(
      joint.joint_name, hardware_interface::HW_IF_POSITION, &joint.position);
    state_interfaces.emplace_back(
      joint.joint_name, hardware_interface::HW_IF_VELOCITY, &joint.velocity);
  }
  return state_interfaces;
}

std::vector<hardware_interface::CommandInterface> GrabSystemHardware::export_command_interfaces()
{
  std::vector<hardware_interface::CommandInterface> command_interfaces;
  command_interfaces.emplace_back(
    left_wheel_.joint_name, hardware_interface::HW_IF_VELOCITY, &left_wheel_.cmd_velocity);
  command_interfaces.emplace_back(
    right_wheel_.joint_name, hardware_interface::HW_IF_VELOCITY, &right_wheel_.cmd_velocity);
  for (auto & joint : manipulator_joints_) {
    command_interfaces.emplace_back(
      joint.joint_name, hardware_interface::HW_IF_POSITION, &joint.cmd_position);
  }
  return command_interfaces;
}
#endif

hardware_interface::CallbackReturn GrabSystemHardware::on_configure(
  const rclcpp_lifecycle::State &)
{
  reset_motion_state();
  if (use_mock_hardware_) {
    start_vacuum_bridge();
    RCLCPP_INFO(kLogger, "Configured GrabSystemHardware in mock hardware mode");
    return hardware_interface::CallbackReturn::SUCCESS;
  }

  std::string err;
  if (!transport_.open_port(serial_port_, baud_rate_, &err)) {
    RCLCPP_ERROR(kLogger, "Failed to configure serial hardware: %s", err.c_str());
    return hardware_interface::CallbackReturn::ERROR;
  }
  start_vacuum_bridge();
  RCLCPP_INFO(
    kLogger,
    "Opened ESP32 serial port '%s' at %d baud",
    serial_port_.c_str(),
    baud_rate_);
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn GrabSystemHardware::on_cleanup(
  const rclcpp_lifecycle::State &)
{
  stop_vacuum_bridge();
  if (!use_mock_hardware_ && transport_.is_open()) {
    transport_.write_all(format_stop());
    transport_.close_port();
  }
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn GrabSystemHardware::on_activate(
  const rclcpp_lifecycle::State &)
{
  cache_interface_handles();
  left_wheel_.velocity = 0.0;
  left_wheel_.cmd_velocity = 0.0;
  right_wheel_.velocity = 0.0;
  right_wheel_.cmd_velocity = 0.0;
  for (auto & joint : manipulator_joints_) {
    joint.velocity = 0.0;
    joint.cmd_position = joint.position;
    int initial_target = 0;
    if (quantize_manipulator_target(joint.cmd_type, joint.cmd_position, initial_target)) {
      joint.last_sent_target = initial_target;
      joint.has_sent_target = true;
    } else {
      joint.last_sent_target = 0;
      joint.has_sent_target = false;
    }
  }
  has_sent_command_ = false;
  last_sent_left_rpm_ = 0;
  last_sent_right_rpm_ = 0;
  last_command_time_ = std::chrono::steady_clock::time_point{};
  last_encoder_time_ = std::chrono::steady_clock::time_point{};
  has_received_encoder_ = false;
  last_encoder_warn_time_ = std::chrono::steady_clock::time_point{};
  last_manip_time_ = std::chrono::steady_clock::time_point{};
  has_received_manip_ = false;
  vacuum_attached_.store(false);
  pending_vacuum_cmd_.store(false);
  has_pending_vacuum_cmd_.store(false);
  last_vacuum_pub_time_ = std::chrono::steady_clock::time_point{};

  write_zero_commands_to_interfaces();
  sync_states_to_interfaces();
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn GrabSystemHardware::on_deactivate(
  const rclcpp_lifecycle::State &)
{
  left_wheel_.cmd_velocity = 0.0;
  right_wheel_.cmd_velocity = 0.0;
  left_wheel_.velocity = 0.0;
  right_wheel_.velocity = 0.0;
  vacuum_attached_.store(false);
  has_pending_vacuum_cmd_.store(false);
  publish_vacuum_state(false);
  write_zero_commands_to_interfaces();
  sync_states_to_interfaces();

  if (!use_mock_hardware_ && transport_.is_open()) {
    std::string err;
    if (!transport_.write_all(format_stop(), &err)) {
      RCLCPP_WARN(kLogger, "Failed to send STOP on deactivate: %s", err.c_str());
    }
    has_sent_command_ = false;
    last_sent_left_rpm_ = 0;
    last_sent_right_rpm_ = 0;
  }
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn GrabSystemHardware::on_shutdown(
  const rclcpp_lifecycle::State &)
{
  stop_vacuum_bridge();
  if (!use_mock_hardware_ && transport_.is_open()) {
    transport_.write_all(format_stop());
    transport_.close_port();
  }
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::return_type GrabSystemHardware::read(
  const rclcpp::Time &,
  const rclcpp::Duration & period)
{
  const double raw_dt = period.seconds();
  const double dt = (std::isfinite(raw_dt) && raw_dt > 0.0) ? raw_dt : 0.0;
  const auto steady_now = std::chrono::steady_clock::now();

  sync_commands_from_interfaces();

  if (use_mock_hardware_) {
    left_wheel_.velocity = left_wheel_.cmd_velocity;
    right_wheel_.velocity = right_wheel_.cmd_velocity;
    left_wheel_.position += left_wheel_.velocity * dt;
    right_wheel_.position += right_wheel_.velocity * dt;

    for (auto & joint : manipulator_joints_) {
      const double prev_pos = joint.position;
      const double max_step = mock_slew_rate(joint.cmd_type) * dt;
      const double delta = joint.cmd_position - joint.position;
      if (std::abs(delta) <= max_step) {
        joint.position = joint.cmd_position;
      } else {
        joint.position += std::copysign(max_step, delta);
      }
      joint.velocity = (dt > 1e-6) ? ((joint.position - prev_pos) / dt) : 0.0;
    }
  } else {
    const auto lines = transport_.read_lines();
    int latest_left_rpm = 0;
    int latest_right_rpm = 0;
    bool got_encoder = false;
    int latest_mast_deg = 0;
    int latest_lift_mm = 0;
    int latest_slide_mm = 0;
    bool latest_vac = false;
    bool got_manip = false;
    for (const auto & line : lines) {
      int parsed_left = 0;
      int parsed_right = 0;
      if (parse_encoder_line(line, parsed_left, parsed_right)) {
        latest_left_rpm = parsed_left;
        latest_right_rpm = parsed_right;
        got_encoder = true;
        continue;
      }
      int parsed_mast = 0;
      int parsed_lift = 0;
      int parsed_slide = 0;
      bool parsed_vac = false;
      if (parse_manipulator_line(line, parsed_mast, parsed_lift, parsed_slide, parsed_vac)) {
        latest_mast_deg = parsed_mast;
        latest_lift_mm = parsed_lift;
        latest_slide_mm = parsed_slide;
        latest_vac = parsed_vac;
        got_manip = true;
      }
    }

    if (got_encoder) {
      left_wheel_.velocity = rpm_to_rad_per_sec(latest_left_rpm);
      right_wheel_.velocity = rpm_to_rad_per_sec(latest_right_rpm);
      last_encoder_time_ = steady_now;
      has_received_encoder_ = true;
    } else if (has_received_encoder_) {
      const double elapsed_sec =
        std::chrono::duration<double>(steady_now - last_encoder_time_).count();
      if (elapsed_sec > encoder_timeout_sec_) {
        left_wheel_.velocity = 0.0;
        right_wheel_.velocity = 0.0;
        const double since_warn =
          (last_encoder_warn_time_ == std::chrono::steady_clock::time_point{}) ?
          2.0 :
          std::chrono::duration<double>(steady_now - last_encoder_warn_time_).count();
        if (since_warn >= 1.0) {
          RCLCPP_WARN(
            kLogger,
            "Encoder telemetry stale (%.2f s > %.2f s timeout) - zeroing wheel velocities",
            elapsed_sec,
            encoder_timeout_sec_);
          last_encoder_warn_time_ = steady_now;
        }
      }
    }

    left_wheel_.position += left_wheel_.velocity * dt;
    right_wheel_.position += right_wheel_.velocity * dt;

    if (got_manip) {
      const double manip_dt = has_received_manip_ ?
        std::chrono::duration<double>(steady_now - last_manip_time_).count() :
        dt;
      last_manip_time_ = steady_now;
      has_received_manip_ = true;

      for (auto & joint : manipulator_joints_) {
        const double prev_pos = joint.position;
        switch (joint.cmd_type) {
          case ManipulatorCommandType::kMastDeg:
            joint.position = deg_to_rad(latest_mast_deg);
            break;
          case ManipulatorCommandType::kLiftMm:
            joint.position = mm_to_meters(latest_lift_mm);
            break;
          case ManipulatorCommandType::kSlideMm:
            joint.position = mm_to_meters(latest_slide_mm);
            break;
          case ManipulatorCommandType::kNone:
          default:
            break;
        }
        joint.velocity = (manip_dt > 1e-6) ? ((joint.position - prev_pos) / manip_dt) : 0.0;
      }

      const bool prev_vac = vacuum_attached_.exchange(latest_vac);
      if (latest_vac != prev_vac) {
        publish_vacuum_state(latest_vac);
        last_vacuum_pub_time_ = steady_now;
      }
    }
  }

  const bool should_pub_vac =
    (last_vacuum_pub_time_ == std::chrono::steady_clock::time_point{}) ||
    (std::chrono::duration<double>(steady_now - last_vacuum_pub_time_).count() >= 0.1);
  if (should_pub_vac) {
    publish_vacuum_state(vacuum_attached_.load());
    last_vacuum_pub_time_ = steady_now;
  }

  sync_states_to_interfaces();
  return hardware_interface::return_type::OK;
}

hardware_interface::return_type GrabSystemHardware::write(
  const rclcpp::Time &,
  const rclcpp::Duration &)
{
  sync_commands_from_interfaces();

  if (use_mock_hardware_) {
    return hardware_interface::return_type::OK;
  }

  const int target_left_rpm = rad_per_sec_to_rpm(left_wheel_.cmd_velocity, max_wheel_rpm_);
  const int target_right_rpm = rad_per_sec_to_rpm(right_wheel_.cmd_velocity, max_wheel_rpm_);

  const auto now = std::chrono::steady_clock::now();
  const auto min_interval = std::chrono::duration<double>(1.0 / command_rate_hz_);
  const auto keepalive_interval = std::chrono::duration<double>(keepalive_period_sec_);
  const bool changed =
    (target_left_rpm != last_sent_left_rpm_) || (target_right_rpm != last_sent_right_rpm_);

  bool should_send_wheels = !has_sent_command_;
  if (!should_send_wheels) {
    const auto elapsed = now - last_command_time_;
    should_send_wheels = (changed && elapsed >= min_interval) || (elapsed >= keepalive_interval);
  }

  std::string payload;
  if (should_send_wheels) {
    payload += format_set_left_rpm(target_left_rpm);
    payload += format_set_right_rpm(target_right_rpm);
  }

  std::vector<std::pair<std::size_t, int>> pending_manip_updates;
  pending_manip_updates.reserve(manipulator_joints_.size());
  for (std::size_t idx = 0; idx < manipulator_joints_.size(); ++idx) {
    const auto & joint = manipulator_joints_[idx];
    int target = 0;
    if (!quantize_manipulator_target(joint.cmd_type, joint.cmd_position, target)) {
      continue;
    }
    if (!joint.has_sent_target || std::abs(target - joint.last_sent_target) >= 1) {
      payload += format_manipulator_command(joint.cmd_type, target);
      pending_manip_updates.emplace_back(idx, target);
    }
  }

  if (has_pending_vacuum_cmd_.exchange(false)) {
    payload += format_set_vacuum(pending_vacuum_cmd_.load());
  }

  if (!payload.empty()) {
    std::string err;
    if (!transport_.write_all(payload, &err)) {
      RCLCPP_ERROR(kLogger, "Serial write error: %s", err.c_str());
      return hardware_interface::return_type::ERROR;
    }
    if (should_send_wheels) {
      last_sent_left_rpm_ = target_left_rpm;
      last_sent_right_rpm_ = target_right_rpm;
      last_command_time_ = now;
      has_sent_command_ = true;
    }
    for (const auto & update : pending_manip_updates) {
      manipulator_joints_[update.first].last_sent_target = update.second;
      manipulator_joints_[update.first].has_sent_target = true;
    }
  }

  return hardware_interface::return_type::OK;
}

void GrabSystemHardware::reset_motion_state()
{
  left_wheel_.position = 0.0;
  left_wheel_.velocity = 0.0;
  left_wheel_.cmd_velocity = 0.0;
  right_wheel_.position = 0.0;
  right_wheel_.velocity = 0.0;
  right_wheel_.cmd_velocity = 0.0;
  for (auto & joint : manipulator_joints_) {
    joint.position = 0.0;
    joint.velocity = 0.0;
    joint.cmd_position = 0.0;
    joint.has_sent_target = false;
    joint.last_sent_target = 0;
  }
  has_sent_command_ = false;
  last_sent_left_rpm_ = 0;
  last_sent_right_rpm_ = 0;
  last_command_time_ = std::chrono::steady_clock::time_point{};
  last_encoder_time_ = std::chrono::steady_clock::time_point{};
  has_received_encoder_ = false;
  last_encoder_warn_time_ = std::chrono::steady_clock::time_point{};
  last_manip_time_ = std::chrono::steady_clock::time_point{};
  has_received_manip_ = false;
  vacuum_attached_.store(false);
  pending_vacuum_cmd_.store(false);
  has_pending_vacuum_cmd_.store(false);
  last_vacuum_pub_time_ = std::chrono::steady_clock::time_point{};
}

GrabSystemHardware::ManipulatorCommandType GrabSystemHardware::classify_manipulator_joint(
  const std::string & joint_name)
{
  if (has_suffix(joint_name, "mast_rotation_joint")) {
    return ManipulatorCommandType::kMastDeg;
  }
  if (has_suffix(joint_name, "lift_joint")) {
    return ManipulatorCommandType::kLiftMm;
  }
  if (has_suffix(joint_name, "suction_slide_joint")) {
    return ManipulatorCommandType::kSlideMm;
  }
  return ManipulatorCommandType::kNone;
}

bool GrabSystemHardware::quantize_manipulator_target(
  ManipulatorCommandType cmd_type,
  double cmd_position,
  int & target_out)
{
  switch (cmd_type) {
    case ManipulatorCommandType::kMastDeg:
      target_out = rad_to_deg_int(cmd_position);
      return true;
    case ManipulatorCommandType::kLiftMm:
    case ManipulatorCommandType::kSlideMm:
      target_out = meters_to_mm_int(cmd_position);
      return true;
    case ManipulatorCommandType::kNone:
    default:
      return false;
  }
}

std::string GrabSystemHardware::format_manipulator_command(
  ManipulatorCommandType cmd_type,
  int target)
{
  switch (cmd_type) {
    case ManipulatorCommandType::kMastDeg:
      return format_set_mast_deg(target);
    case ManipulatorCommandType::kLiftMm:
      return format_set_lift_mm(target);
    case ManipulatorCommandType::kSlideMm:
      return format_set_slide_mm(target);
    case ManipulatorCommandType::kNone:
    default:
      return {};
  }
}

double GrabSystemHardware::mock_slew_rate(ManipulatorCommandType cmd_type)
{
  switch (cmd_type) {
    case ManipulatorCommandType::kMastDeg:
      return 1.57;
    case ManipulatorCommandType::kLiftMm:
      return 0.15;
    case ManipulatorCommandType::kSlideMm:
      return 0.20;
    case ManipulatorCommandType::kNone:
    default:
      return 1.0;
  }
}

void GrabSystemHardware::start_vacuum_bridge()
{
  if (vacuum_node_ || !rclcpp::ok()) {
    return;
  }
  vacuum_node_ = std::make_shared<rclcpp::Node>("grab_hardware_vacuum_bridge");
  vacuum_pub_ = vacuum_node_->create_publisher<std_msgs::msg::Bool>(
    "/grab/vacuum/attached", rclcpp::QoS(10));
  vacuum_service_ = vacuum_node_->create_service<std_srvs::srv::SetBool>(
    "/grab/vacuum/set",
    [this](
      const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
      std::shared_ptr<std_srvs::srv::SetBool::Response> response)
    {
      const bool enable = request->data;
      if (use_mock_hardware_) {
        vacuum_attached_.store(enable);
        publish_vacuum_state(enable);
        response->success = true;
        response->message = enable ? "Mock vacuum enabled" : "Mock vacuum disabled";
      } else {
        pending_vacuum_cmd_.store(enable);
        has_pending_vacuum_cmd_.store(true);
        response->success = true;
        response->message = enable ? "Queued VAC 1" : "Queued VAC 0";
      }
    });

  vacuum_executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  vacuum_executor_->add_node(vacuum_node_);
  vacuum_spin_thread_ = std::thread(
    [this]() {
      if (vacuum_executor_) {
        vacuum_executor_->spin();
      }
    });
}

void GrabSystemHardware::stop_vacuum_bridge()
{
  if (vacuum_executor_) {
    vacuum_executor_->cancel();
  }
  if (vacuum_spin_thread_.joinable()) {
    vacuum_spin_thread_.join();
  }
  if (vacuum_executor_ && vacuum_node_) {
    vacuum_executor_->remove_node(vacuum_node_);
  }
  vacuum_service_.reset();
  vacuum_pub_.reset();
  vacuum_executor_.reset();
  vacuum_node_.reset();
}

void GrabSystemHardware::publish_vacuum_state(bool attached)
{
  if (!vacuum_pub_ || !rclcpp::ok()) {
    return;
  }
  std_msgs::msg::Bool msg;
  msg.data = attached;
  vacuum_pub_->publish(msg);
}

void GrabSystemHardware::cache_interface_handles()
{
#if defined(GRAB_HW_USE_MANAGED_INTERFACES) && GRAB_HW_USE_MANAGED_INTERFACES
  auto lookup_state = [this](const std::string & name) {
      return has_state(name) ? get_state_interface_handle(name) : nullptr;
    };
  auto lookup_command = [this](const std::string & name) {
      return has_command(name) ? get_command_interface_handle(name) : nullptr;
    };

  left_wheel_.pos_state_handle =
    lookup_state(left_wheel_.joint_name + "/" + hardware_interface::HW_IF_POSITION);
  left_wheel_.vel_state_handle =
    lookup_state(left_wheel_.joint_name + "/" + hardware_interface::HW_IF_VELOCITY);
  left_wheel_.vel_cmd_handle =
    lookup_command(left_wheel_.joint_name + "/" + hardware_interface::HW_IF_VELOCITY);

  right_wheel_.pos_state_handle =
    lookup_state(right_wheel_.joint_name + "/" + hardware_interface::HW_IF_POSITION);
  right_wheel_.vel_state_handle =
    lookup_state(right_wheel_.joint_name + "/" + hardware_interface::HW_IF_VELOCITY);
  right_wheel_.vel_cmd_handle =
    lookup_command(right_wheel_.joint_name + "/" + hardware_interface::HW_IF_VELOCITY);

  for (auto & joint : manipulator_joints_) {
    joint.pos_state_handle =
      lookup_state(joint.joint_name + "/" + hardware_interface::HW_IF_POSITION);
    joint.vel_state_handle =
      lookup_state(joint.joint_name + "/" + hardware_interface::HW_IF_VELOCITY);
    joint.pos_cmd_handle =
      lookup_command(joint.joint_name + "/" + hardware_interface::HW_IF_POSITION);
  }
#endif
}

void GrabSystemHardware::sync_states_to_interfaces()
{
#if defined(GRAB_HW_USE_MANAGED_INTERFACES) && GRAB_HW_USE_MANAGED_INTERFACES
  if (left_wheel_.pos_state_handle) {
    (void)set_state(left_wheel_.pos_state_handle, left_wheel_.position, false);
  }
  if (left_wheel_.vel_state_handle) {
    (void)set_state(left_wheel_.vel_state_handle, left_wheel_.velocity, false);
  }
  if (right_wheel_.pos_state_handle) {
    (void)set_state(right_wheel_.pos_state_handle, right_wheel_.position, false);
  }
  if (right_wheel_.vel_state_handle) {
    (void)set_state(right_wheel_.vel_state_handle, right_wheel_.velocity, false);
  }
  for (const auto & joint : manipulator_joints_) {
    if (joint.pos_state_handle) {
      (void)set_state(joint.pos_state_handle, joint.position, false);
    }
    if (joint.vel_state_handle) {
      (void)set_state(joint.vel_state_handle, joint.velocity, false);
    }
  }
#endif
}

void GrabSystemHardware::sync_commands_from_interfaces()
{
#if defined(GRAB_HW_USE_MANAGED_INTERFACES) && GRAB_HW_USE_MANAGED_INTERFACES
  double val = 0.0;
  if (left_wheel_.vel_cmd_handle && get_command(left_wheel_.vel_cmd_handle, val, false)) {
    left_wheel_.cmd_velocity = sanitize_finite(val, 0.0);
  }
  if (right_wheel_.vel_cmd_handle && get_command(right_wheel_.vel_cmd_handle, val, false)) {
    right_wheel_.cmd_velocity = sanitize_finite(val, 0.0);
  }
  for (auto & joint : manipulator_joints_) {
    if (joint.pos_cmd_handle && get_command(joint.pos_cmd_handle, val, false)) {
      joint.cmd_position = sanitize_finite(val, joint.position);
    }
  }
#else
  left_wheel_.cmd_velocity = sanitize_finite(left_wheel_.cmd_velocity, 0.0);
  right_wheel_.cmd_velocity = sanitize_finite(right_wheel_.cmd_velocity, 0.0);
  for (auto & joint : manipulator_joints_) {
    joint.cmd_position = sanitize_finite(joint.cmd_position, joint.position);
  }
#endif
}

void GrabSystemHardware::write_zero_commands_to_interfaces()
{
#if defined(GRAB_HW_USE_MANAGED_INTERFACES) && GRAB_HW_USE_MANAGED_INTERFACES
  if (left_wheel_.vel_cmd_handle) {
    (void)set_command(left_wheel_.vel_cmd_handle, 0.0, true);
  }
  if (right_wheel_.vel_cmd_handle) {
    (void)set_command(right_wheel_.vel_cmd_handle, 0.0, true);
  }
  for (const auto & joint : manipulator_joints_) {
    if (joint.pos_cmd_handle) {
      (void)set_command(joint.pos_cmd_handle, joint.cmd_position, true);
    }
  }
#endif
}

}  // namespace grab_hardware

PLUGINLIB_EXPORT_CLASS(grab_hardware::GrabSystemHardware, hardware_interface::SystemInterface)
