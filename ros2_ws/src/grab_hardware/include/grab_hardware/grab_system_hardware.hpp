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

#ifndef GRAB_HARDWARE__GRAB_SYSTEM_HARDWARE_HPP_
#define GRAB_HARDWARE__GRAB_SYSTEM_HARDWARE_HPP_

#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "grab_hardware/esp32_protocol.hpp"
#include "grab_hardware/esp32_serial_transport.hpp"
#include "hardware_interface/handle.hpp"
#include "hardware_interface/hardware_info.hpp"
#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/types/hardware_interface_return_values.hpp"
#include "rclcpp/duration.hpp"
#include "rclcpp/executors/single_threaded_executor.hpp"
#include "rclcpp/macros.hpp"
#include "rclcpp/node.hpp"
#include "rclcpp/publisher.hpp"
#include "rclcpp/service.hpp"
#include "rclcpp/time.hpp"
#include "rclcpp_lifecycle/node_interfaces/lifecycle_node_interface.hpp"
#include "rclcpp_lifecycle/state.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_srvs/srv/set_bool.hpp"

#if defined(GRAB_HW_USE_INTERFACE_PARAMS) && GRAB_HW_USE_INTERFACE_PARAMS
#include "hardware_interface/types/hardware_component_interface_params.hpp"
#endif

namespace grab_hardware
{

class GrabSystemHardware : public hardware_interface::SystemInterface
{
public:
  RCLCPP_SHARED_PTR_DEFINITIONS(GrabSystemHardware)

  ~GrabSystemHardware() override;

#if defined(GRAB_HW_USE_INTERFACE_PARAMS) && GRAB_HW_USE_INTERFACE_PARAMS
  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareComponentInterfaceParams & params) override;
#else
  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareInfo & info) override;
#endif

#if !(defined(GRAB_HW_USE_MANAGED_INTERFACES) && GRAB_HW_USE_MANAGED_INTERFACES)
  std::vector<hardware_interface::StateInterface> export_state_interfaces() override;
  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override;
#endif

  hardware_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::CallbackReturn on_cleanup(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::CallbackReturn on_shutdown(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::return_type read(
    const rclcpp::Time & time,
    const rclcpp::Duration & period) override;

  hardware_interface::return_type write(
    const rclcpp::Time & time,
    const rclcpp::Duration & period) override;

private:
  struct WheelState
  {
    std::string joint_name;
    double position{0.0};
    double velocity{0.0};
    double cmd_velocity{0.0};
#if defined(GRAB_HW_USE_MANAGED_INTERFACES) && GRAB_HW_USE_MANAGED_INTERFACES
    hardware_interface::StateInterface::SharedPtr pos_state_handle;
    hardware_interface::StateInterface::SharedPtr vel_state_handle;
    hardware_interface::CommandInterface::SharedPtr vel_cmd_handle;
#endif
  };

  enum class ManipulatorCommandType
  {
    kNone,
    kMastDeg,
    kLiftMm,
    kSlideMm,
  };

  struct ManipulatorJointState
  {
    std::string joint_name;
    ManipulatorCommandType cmd_type{ManipulatorCommandType::kNone};
    double position{0.0};
    double velocity{0.0};
    double cmd_position{0.0};
    bool has_sent_target{false};
    int last_sent_target{0};
#if defined(GRAB_HW_USE_MANAGED_INTERFACES) && GRAB_HW_USE_MANAGED_INTERFACES
    hardware_interface::StateInterface::SharedPtr pos_state_handle;
    hardware_interface::StateInterface::SharedPtr vel_state_handle;
    hardware_interface::CommandInterface::SharedPtr pos_cmd_handle;
#endif
  };

  hardware_interface::CallbackReturn init_from_hardware_info();
  void reset_motion_state();
  void cache_interface_handles();
  void sync_states_to_interfaces();
  void sync_commands_from_interfaces();
  void write_zero_commands_to_interfaces();
  static ManipulatorCommandType classify_manipulator_joint(const std::string & joint_name);
  static bool quantize_manipulator_target(
    ManipulatorCommandType cmd_type,
    double cmd_position,
    int & target_out);
  static std::string format_manipulator_command(ManipulatorCommandType cmd_type, int target);
  static double mock_slew_rate(ManipulatorCommandType cmd_type);
  void start_vacuum_bridge();
  void stop_vacuum_bridge();
  void publish_vacuum_state(bool attached);

  bool use_mock_hardware_{false};
  std::string serial_port_{"/dev/grab_esp32"};
  int baud_rate_{115200};
  double command_rate_hz_{10.0};
  int max_wheel_rpm_{kDefaultMaxWheelRpm};
  double keepalive_period_sec_{0.25};
  double encoder_timeout_sec_{0.5};

  WheelState left_wheel_;
  WheelState right_wheel_;
  std::vector<ManipulatorJointState> manipulator_joints_;

  Esp32SerialTransport transport_;
  bool has_sent_command_{false};
  int last_sent_left_rpm_{0};
  int last_sent_right_rpm_{0};
  std::chrono::steady_clock::time_point last_command_time_{};
  std::chrono::steady_clock::time_point last_encoder_time_{};
  bool has_received_encoder_{false};
  std::chrono::steady_clock::time_point last_encoder_warn_time_{};
  std::chrono::steady_clock::time_point last_manip_time_{};
  bool has_received_manip_{false};

  rclcpp::Node::SharedPtr vacuum_node_;
  std::shared_ptr<rclcpp::executors::SingleThreadedExecutor> vacuum_executor_;
  std::thread vacuum_spin_thread_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr vacuum_service_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr vacuum_pub_;
  std::atomic<bool> vacuum_attached_{false};
  std::atomic<bool> pending_vacuum_cmd_{false};
  std::atomic<bool> has_pending_vacuum_cmd_{false};
  std::chrono::steady_clock::time_point last_vacuum_pub_time_{};
};

}  // namespace grab_hardware

#endif  // GRAB_HARDWARE__GRAB_SYSTEM_HARDWARE_HPP_
