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

#include <fcntl.h>
#include <gtest/gtest.h>
#include <stdlib.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "grab_hardware/esp32_protocol.hpp"
#include "grab_hardware/grab_system_hardware.hpp"
#include "hardware_interface/component_parser.hpp"
#include "hardware_interface/hardware_component.hpp"
#include "hardware_interface/types/hardware_interface_return_values.hpp"
#include "lifecycle_msgs/msg/state.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_srvs/srv/set_bool.hpp"

#if defined(GRAB_HW_USE_INTERFACE_PARAMS) && GRAB_HW_USE_INTERFACE_PARAMS
#include "hardware_interface/types/hardware_component_params.hpp"
#endif

namespace
{

constexpr char kMockRobotUrdf[] =
  R"(
<robot name="grab_test_robot">
  <link name="base_link"/>
  <link name="left_wheel_link"/>
  <link name="right_wheel_link"/>
  <link name="mast_rotator_link"/>
  <link name="lift_carriage_link"/>
  <link name="suction_head_link"/>

  <joint name="left_wheel_joint" type="continuous">
    <parent link="base_link"/>
    <child link="left_wheel_link"/>
  </joint>
  <joint name="right_wheel_joint" type="continuous">
    <parent link="base_link"/>
    <child link="right_wheel_link"/>
  </joint>
  <joint name="mast_rotation_joint" type="revolute">
    <parent link="base_link"/>
    <child link="mast_rotator_link"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="1.5"/>
  </joint>
  <joint name="lift_joint" type="prismatic">
    <parent link="mast_rotator_link"/>
    <child link="lift_carriage_link"/>
    <limit lower="0.0" upper="0.27" effort="100" velocity="0.25"/>
  </joint>
  <joint name="suction_slide_joint" type="prismatic">
    <parent link="lift_carriage_link"/>
    <child link="suction_head_link"/>
    <limit lower="0.0" upper="0.145" effort="15" velocity="0.2"/>
  </joint>

  <ros2_control name="GrabSameBomSystem" type="system">
    <hardware>
      <plugin>grab_hardware/GrabSystemHardware</plugin>
      <param name="serial_port">/dev/null</param>
      <param name="baud_rate">115200</param>
      <param name="use_mock_hardware">true</param>
      <param name="command_rate_hz">10.0</param>
      <param name="max_wheel_rpm">100</param>
    </hardware>
    <joint name="left_wheel_joint">
      <command_interface name="velocity"/>
      <state_interface name="position"/>
      <state_interface name="velocity"/>
    </joint>
    <joint name="right_wheel_joint">
      <command_interface name="velocity"/>
      <state_interface name="position"/>
      <state_interface name="velocity"/>
    </joint>
    <joint name="mast_rotation_joint">
      <command_interface name="position"/>
      <state_interface name="position"/>
      <state_interface name="velocity"/>
    </joint>
    <joint name="lift_joint">
      <command_interface name="position"/>
      <state_interface name="position"/>
      <state_interface name="velocity"/>
    </joint>
    <joint name="suction_slide_joint">
      <command_interface name="position"/>
      <state_interface name="position"/>
      <state_interface name="velocity"/>
    </joint>
  </ros2_control>
</robot>
)";

class RclcppTestEnvironment : public ::testing::Environment
{
public:
  void SetUp() override
  {
    if (!rclcpp::ok()) {
      rclcpp::init(0, nullptr);
    }
  }

  void TearDown() override
  {
    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }
  }
};

}  // namespace

TEST(Esp32ProtocolTest, FormatCommands)
{
  EXPECT_EQ(grab_hardware::kDefaultMaxWheelRpm, 100);

  EXPECT_EQ(grab_hardware::format_set_left_rpm(0), "SET A 0\n");
  EXPECT_EQ(grab_hardware::format_set_left_rpm(85), "SET A 85\n");
  EXPECT_EQ(grab_hardware::format_set_left_rpm(-100), "SET A -100\n");

  EXPECT_EQ(grab_hardware::format_set_right_rpm(0), "SET B 0\n");
  EXPECT_EQ(grab_hardware::format_set_right_rpm(42), "SET B 42\n");
  EXPECT_EQ(grab_hardware::format_set_right_rpm(-60), "SET B -60\n");

  EXPECT_EQ(grab_hardware::format_stop(), "STOP\n");
  EXPECT_EQ(grab_hardware::format_home(), "HOME\n");
  EXPECT_EQ(grab_hardware::format_set_mast_deg(0), "SET MAST 0\n");
  EXPECT_EQ(grab_hardware::format_set_mast_deg(-90), "SET MAST -90\n");
  EXPECT_EQ(grab_hardware::format_set_lift_mm(125), "SET LIFT 125\n");
  EXPECT_EQ(grab_hardware::format_set_slide_mm(145), "SET SLIDE 145\n");
  EXPECT_EQ(grab_hardware::format_set_vacuum(true), "VAC 1\n");
  EXPECT_EQ(grab_hardware::format_set_vacuum(false), "VAC 0\n");
}

TEST(Esp32ProtocolTest, RadPerSecAndRpmConversions)
{
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kTwoPi = 2.0 * kPi;

  EXPECT_EQ(grab_hardware::rad_per_sec_to_rpm(0.0), 0);
  EXPECT_EQ(grab_hardware::rad_per_sec_to_rpm(kTwoPi), 60);
  EXPECT_EQ(grab_hardware::rad_per_sec_to_rpm(-kTwoPi), -60);
  EXPECT_EQ(grab_hardware::rad_per_sec_to_rpm(100.0), 100);
  EXPECT_EQ(grab_hardware::rad_per_sec_to_rpm(-100.0), -100);
  EXPECT_EQ(grab_hardware::rad_per_sec_to_rpm(100.0, 200), 200);
  EXPECT_EQ(grab_hardware::rad_per_sec_to_rpm(-100.0, 200), -200);
  EXPECT_EQ(
    grab_hardware::rad_per_sec_to_rpm(std::numeric_limits<double>::quiet_NaN()), 0);
  EXPECT_EQ(
    grab_hardware::rad_per_sec_to_rpm(std::numeric_limits<double>::infinity()), 0);

  EXPECT_NEAR(grab_hardware::rpm_to_rad_per_sec(60), kTwoPi, 1e-9);
  EXPECT_NEAR(grab_hardware::rpm_to_rad_per_sec(-30), -0.5 * kTwoPi, 1e-9);

  for (int rpm = -90; rpm <= 90; rpm += 15) {
    const double rad_s = grab_hardware::rpm_to_rad_per_sec(rpm);
    EXPECT_EQ(grab_hardware::rad_per_sec_to_rpm(rad_s), rpm);
  }

  EXPECT_EQ(grab_hardware::rad_to_deg_int(0.0), 0);
  EXPECT_EQ(grab_hardware::rad_to_deg_int(kPi / 2.0), 90);
  EXPECT_EQ(grab_hardware::rad_to_deg_int(-kPi / 4.0), -45);
  EXPECT_EQ(grab_hardware::rad_to_deg_int(std::numeric_limits<double>::quiet_NaN()), 0);
  EXPECT_EQ(grab_hardware::rad_to_deg_int(std::numeric_limits<double>::infinity()), 0);

  EXPECT_EQ(grab_hardware::meters_to_mm_int(0.0), 0);
  EXPECT_EQ(grab_hardware::meters_to_mm_int(0.145), 145);
  EXPECT_EQ(grab_hardware::meters_to_mm_int(-0.002), -2);
  EXPECT_EQ(grab_hardware::meters_to_mm_int(std::numeric_limits<double>::quiet_NaN()), 0);
  EXPECT_EQ(grab_hardware::meters_to_mm_int(std::numeric_limits<double>::infinity()), 0);
  EXPECT_NEAR(grab_hardware::deg_to_rad(-90), -kPi / 2.0, 1e-9);
  EXPECT_NEAR(grab_hardware::mm_to_meters(597), 0.597, 1e-9);
}

TEST(Esp32ProtocolTest, ParseValidManipulatorLines)
{
  int mast = 999;
  int lift = 999;
  int slide = 999;
  bool vac = true;

  EXPECT_TRUE(
    grab_hardware::parse_manipulator_line(
      "[Manip] M:-27 L:250 S:90 V:1\n", mast, lift, slide, vac));
  EXPECT_EQ(mast, -27);
  EXPECT_EQ(lift, 250);
  EXPECT_EQ(slide, 90);
  EXPECT_TRUE(vac);

  EXPECT_TRUE(
    grab_hardware::parse_manipulator_line(
      "  [Manip]  M: 0 L: -172 S: 0 V: 0 \r\n", mast, lift, slide, vac));
  EXPECT_EQ(mast, 0);
  EXPECT_EQ(lift, -172);
  EXPECT_EQ(slide, 0);
  EXPECT_FALSE(vac);
}

TEST(Esp32ProtocolTest, RejectInvalidManipulatorLines)
{
  int mast = 11;
  int lift = 22;
  int slide = 33;
  bool vac = true;

  const std::vector<std::string> bad_lines = {
    "",
    "[Encoder] L:0 RPM  R:0 RPM",
    "[Manip] M:0 L:0 S:0",
    "[Manip] M:0 L:0 S:0 V:2",
    "[Manip] M:0 L:0 S:0 V:-1",
    "[Manip] M:abc L:0 S:0 V:0",
    "[Manip] M:0 L:0 S:0 V:1 extra",
  };

  for (const auto & line : bad_lines) {
    EXPECT_FALSE(
      grab_hardware::parse_manipulator_line(line, mast, lift, slide, vac)) << "Line: " << line;
    EXPECT_EQ(mast, 11);
    EXPECT_EQ(lift, 22);
    EXPECT_EQ(slide, 33);
    EXPECT_TRUE(vac);
  }
}

TEST(Esp32ProtocolTest, ParseValidEncoderLines)
{
  int left = -1;
  int right = -1;

  EXPECT_TRUE(grab_hardware::parse_encoder_line("[Encoder] L:0 RPM  R:0 RPM\n", left, right));
  EXPECT_EQ(left, 0);
  EXPECT_EQ(right, 0);

  EXPECT_TRUE(
    grab_hardware::parse_encoder_line("[Encoder] L:-45 RPM  R:120 RPM\r\n", left, right));
  EXPECT_EQ(left, -45);
  EXPECT_EQ(right, 120);

  EXPECT_TRUE(
    grab_hardware::parse_encoder_line("  [Encoder]   L: 78 RPM R: -12 RPM  ", left, right));
  EXPECT_EQ(left, 78);
  EXPECT_EQ(right, -12);
}

TEST(Esp32ProtocolTest, IgnoreNonEncoderAndMalformedLines)
{
  int left = 77;
  int right = 88;

  const std::vector<std::string> ignored_or_bad = {
    "",
    "==================================================",
    "   GRAB: Goods Retrieval Autonomous Bot (ESP32)",
    "[INIT] Firmware baseline initialized.",
    "[MotorControl] Initialized hardware and PID.",
    "[CMD] Set Left RPM to 50",
    "[CMD] Stop command received",
    "[WATCHDOG] No command for 5s - motors stopped",
    "[PID] L actual:10 target:10 PWM:20 | R actual:10 target:10 PWM:20",
    "[Encoder] L:10 RPM",
    "[Encoder] L:abc RPM  R:10 RPM",
    "[Encoder] L:10abc RPM  R:10 RPM",
    "[Encoder] L:10 RPM  R:20",
    "[Encoder] L:10 RPM  R:20 RPM extra",
    "[Encoder] L:999999999999999999999 RPM  R:0 RPM",
  };

  for (const auto & line : ignored_or_bad) {
    EXPECT_FALSE(grab_hardware::parse_encoder_line(line, left, right)) << "Line: " << line;
    EXPECT_EQ(left, 77);
    EXPECT_EQ(right, 88);
  }
}

#if defined(GRAB_HW_USE_INTERFACE_PARAMS) && GRAB_HW_USE_INTERFACE_PARAMS
TEST(GrabSystemHardwareTest, MockModeLifecycleAndIntegration)
{
  const auto infos = hardware_interface::parse_control_resources_from_urdf(kMockRobotUrdf);
  ASSERT_EQ(infos.size(), 1U);

  hardware_interface::HardwareComponentParams params;
  params.hardware_info = infos[0];
  params.clock = std::make_shared<rclcpp::Clock>(RCL_STEADY_TIME);
  params.logger = rclcpp::get_logger("grab_hardware_test");

  hardware_interface::HardwareComponent component(
    std::make_unique<grab_hardware::GrabSystemHardware>());

  const auto & init_state = component.initialize(params);
  ASSERT_EQ(init_state.id(), lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED);

  auto state_ifaces = component.export_state_interfaces();
  auto cmd_ifaces = component.export_command_interfaces();
  EXPECT_EQ(state_ifaces.size(), 10U);
  EXPECT_EQ(cmd_ifaces.size(), 5U);

  std::unordered_map<std::string, hardware_interface::StateInterface::ConstSharedPtr> state_map;
  for (const auto & iface : state_ifaces) {
    state_map[iface->get_name()] = iface;
  }
  std::unordered_map<std::string, hardware_interface::CommandInterface::SharedPtr> cmd_map;
  for (const auto & iface : cmd_ifaces) {
    cmd_map[iface->get_name()] = iface;
  }

  ASSERT_EQ(
    component.configure().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(
    component.activate().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE);

  ASSERT_TRUE(cmd_map["left_wheel_joint/velocity"]->set_value(2.5, true));
  ASSERT_TRUE(cmd_map["right_wheel_joint/velocity"]->set_value(-1.5, true));
  ASSERT_TRUE(cmd_map["mast_rotation_joint/position"]->set_value(0.75, true));
  ASSERT_TRUE(cmd_map["lift_joint/position"]->set_value(0.18, true));
  ASSERT_TRUE(cmd_map["suction_slide_joint/position"]->set_value(0.09, true));

  const rclcpp::Time now(0, 0, RCL_STEADY_TIME);
  const rclcpp::Duration dt = rclcpp::Duration::from_seconds(0.1);
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(component.write(now, dt), hardware_interface::return_type::OK);
    ASSERT_EQ(component.read(now, dt), hardware_interface::return_type::OK);
  }

  EXPECT_NEAR(
    state_map["left_wheel_joint/velocity"]->get_optional().value_or(0.0), 2.5, 1e-9);
  EXPECT_NEAR(
    state_map["right_wheel_joint/velocity"]->get_optional().value_or(0.0), -1.5, 1e-9);
  EXPECT_NEAR(
    state_map["left_wheel_joint/position"]->get_optional().value_or(0.0), 1.25, 1e-9);
  EXPECT_NEAR(
    state_map["right_wheel_joint/position"]->get_optional().value_or(0.0), -0.75, 1e-9);

  EXPECT_NEAR(
    state_map["mast_rotation_joint/position"]->get_optional().value_or(0.0), 0.75, 1e-9);
  EXPECT_NEAR(
    state_map["lift_joint/position"]->get_optional().value_or(0.0), 0.075, 1e-9);
  EXPECT_NEAR(
    state_map["lift_joint/velocity"]->get_optional().value_or(0.0), 0.15, 1e-9);
  EXPECT_NEAR(
    state_map["suction_slide_joint/position"]->get_optional().value_or(0.0), 0.09, 1e-9);

  for (int i = 0; i < 10; ++i) {
    ASSERT_EQ(component.write(now, dt), hardware_interface::return_type::OK);
    ASSERT_EQ(component.read(now, dt), hardware_interface::return_type::OK);
  }
  EXPECT_NEAR(
    state_map["lift_joint/position"]->get_optional().value_or(0.0), 0.18, 1e-9);

  ASSERT_EQ(
    component.deactivate().id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  EXPECT_NEAR(
    state_map["left_wheel_joint/velocity"]->get_optional().value_or(99.0), 0.0, 1e-9);
  EXPECT_NEAR(
    state_map["right_wheel_joint/velocity"]->get_optional().value_or(99.0), 0.0, 1e-9);
}

TEST(GrabSystemHardwareTest, RejectsInvalidConfiguration)
{
  auto infos = hardware_interface::parse_control_resources_from_urdf(kMockRobotUrdf);
  ASSERT_EQ(infos.size(), 1U);
  infos[0].hardware_parameters["use_mock_hardware"] = "invalid_bool";

  hardware_interface::HardwareComponentParams params;
  params.hardware_info = infos[0];
  params.clock = std::make_shared<rclcpp::Clock>(RCL_STEADY_TIME);
  params.logger = rclcpp::get_logger("grab_hardware_test");

  hardware_interface::HardwareComponent component(
    std::make_unique<grab_hardware::GrabSystemHardware>());
  const auto & state = component.initialize(params);
  EXPECT_NE(state.id(), lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED);
}

TEST(GrabSystemHardwareTest, SerialModeClamps100RpmAndSendsManipulatorOnChange)
{
  const int master_fd = ::posix_openpt(O_RDWR | O_NOCTTY);
  ASSERT_GE(master_fd, 0);
  ASSERT_EQ(::grantpt(master_fd), 0);
  ASSERT_EQ(::unlockpt(master_fd), 0);
  char slave_name[128]{};
  ASSERT_EQ(::ptsname_r(master_fd, slave_name, sizeof(slave_name)), 0);
  ASSERT_EQ(::fcntl(master_fd, F_SETFL, O_NONBLOCK), 0);

  auto read_master = [master_fd]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      std::string out;
      char buf[256];
      while (true) {
        const ssize_t n = ::read(master_fd, buf, sizeof(buf));
        if (n > 0) {
          out.append(buf, static_cast<std::size_t>(n));
        } else {
          break;
        }
      }
      return out;
    };

  auto infos = hardware_interface::parse_control_resources_from_urdf(kMockRobotUrdf);
  ASSERT_EQ(infos.size(), 1U);
  infos[0].hardware_parameters["use_mock_hardware"] = "false";
  infos[0].hardware_parameters["serial_port"] = slave_name;
  infos[0].hardware_parameters.erase("max_wheel_rpm");

  hardware_interface::HardwareComponentParams params;
  params.hardware_info = infos[0];
  params.clock = std::make_shared<rclcpp::Clock>(RCL_STEADY_TIME);
  params.logger = rclcpp::get_logger("grab_hardware_serial_test");

  hardware_interface::HardwareComponent component(
    std::make_unique<grab_hardware::GrabSystemHardware>());
  ASSERT_EQ(
    component.initialize(params).id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED);

  auto state_ifaces = component.export_state_interfaces();
  auto cmd_ifaces = component.export_command_interfaces();
  std::unordered_map<std::string, hardware_interface::CommandInterface::SharedPtr> cmd_map;
  for (const auto & iface : cmd_ifaces) {
    cmd_map[iface->get_name()] = iface;
  }

  ASSERT_EQ(component.configure().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(component.activate().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE);
  (void)read_master();

  constexpr double kPi = 3.14159265358979323846;
  ASSERT_TRUE(cmd_map["left_wheel_joint/velocity"]->set_value(50.0, true));
  ASSERT_TRUE(cmd_map["right_wheel_joint/velocity"]->set_value(-50.0, true));
  ASSERT_TRUE(cmd_map["mast_rotation_joint/position"]->set_value(kPi / 4.0, true));
  ASSERT_TRUE(cmd_map["lift_joint/position"]->set_value(0.18, true));
  ASSERT_TRUE(cmd_map["suction_slide_joint/position"]->set_value(0.09, true));

  const rclcpp::Time now(0, 0, RCL_STEADY_TIME);
  const rclcpp::Duration dt = rclcpp::Duration::from_seconds(0.02);
  ASSERT_EQ(component.write(now, dt), hardware_interface::return_type::OK);

  const std::string first_tx = read_master();
  EXPECT_NE(first_tx.find("SET A 100\n"), std::string::npos);
  EXPECT_NE(first_tx.find("SET B -100\n"), std::string::npos);
  EXPECT_NE(first_tx.find("SET MAST 45\n"), std::string::npos);
  EXPECT_NE(first_tx.find("SET LIFT 180\n"), std::string::npos);
  EXPECT_NE(first_tx.find("SET SLIDE 90\n"), std::string::npos);

  ASSERT_TRUE(cmd_map["mast_rotation_joint/position"]->set_value(kPi / 4.0 + 0.002, true));
  ASSERT_TRUE(cmd_map["lift_joint/position"]->set_value(0.1802, true));
  ASSERT_TRUE(cmd_map["suction_slide_joint/position"]->set_value(0.0902, true));
  ASSERT_EQ(component.write(now, dt), hardware_interface::return_type::OK);

  const std::string second_tx = read_master();
  EXPECT_EQ(second_tx.find("SET MAST"), std::string::npos);
  EXPECT_EQ(second_tx.find("SET LIFT"), std::string::npos);
  EXPECT_EQ(second_tx.find("SET SLIDE"), std::string::npos);

  ASSERT_EQ(component.deactivate().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  const std::string stop_tx = read_master();
  EXPECT_NE(stop_tx.find("STOP\n"), std::string::npos);
  ASSERT_EQ(component.cleanup().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED);
  ::close(master_fd);
}

TEST(GrabSystemHardwareTest, SerialModeManipTelemetryVacuumBridgeAndEncoderTimeout)
{
  const int master_fd = ::posix_openpt(O_RDWR | O_NOCTTY);
  ASSERT_GE(master_fd, 0);
  ASSERT_EQ(::grantpt(master_fd), 0);
  ASSERT_EQ(::unlockpt(master_fd), 0);
  char slave_name[128]{};
  ASSERT_EQ(::ptsname_r(master_fd, slave_name, sizeof(slave_name)), 0);
  ASSERT_EQ(::fcntl(master_fd, F_SETFL, O_NONBLOCK), 0);

  auto read_master = [master_fd]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      std::string out;
      char buf[256];
      while (true) {
        const ssize_t n = ::read(master_fd, buf, sizeof(buf));
        if (n > 0) {
          out.append(buf, static_cast<std::size_t>(n));
        } else {
          break;
        }
      }
      return out;
    };

  auto infos = hardware_interface::parse_control_resources_from_urdf(kMockRobotUrdf);
  ASSERT_EQ(infos.size(), 1U);
  infos[0].hardware_parameters["use_mock_hardware"] = "false";
  infos[0].hardware_parameters["serial_port"] = slave_name;
  infos[0].hardware_parameters["encoder_timeout_sec"] = "0.10";

  hardware_interface::HardwareComponentParams params;
  params.hardware_info = infos[0];
  params.clock = std::make_shared<rclcpp::Clock>(RCL_STEADY_TIME);
  params.logger = rclcpp::get_logger("grab_hardware_telemetry_test");

  hardware_interface::HardwareComponent component(
    std::make_unique<grab_hardware::GrabSystemHardware>());
  ASSERT_EQ(
    component.initialize(params).id(),
    lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED);

  auto state_ifaces = component.export_state_interfaces();
  auto cmd_ifaces = component.export_command_interfaces();
  std::unordered_map<std::string, hardware_interface::StateInterface::ConstSharedPtr> state_map;
  for (const auto & iface : state_ifaces) {
    state_map[iface->get_name()] = iface;
  }
  std::unordered_map<std::string, hardware_interface::CommandInterface::SharedPtr> cmd_map;
  for (const auto & iface : cmd_ifaces) {
    cmd_map[iface->get_name()] = iface;
  }

  ASSERT_EQ(component.configure().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(component.activate().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE);
  (void)read_master();

  // Command non-zero manipulator targets, verify read() does NOT blindly echo them.
  ASSERT_TRUE(cmd_map["mast_rotation_joint/position"]->set_value(1.5, true));
  ASSERT_TRUE(cmd_map["lift_joint/position"]->set_value(0.25, true));
  const rclcpp::Time now(0, 0, RCL_STEADY_TIME);
  const rclcpp::Duration dt = rclcpp::Duration::from_seconds(0.05);
  ASSERT_EQ(component.read(now, dt), hardware_interface::return_type::OK);
  EXPECT_NEAR(
    state_map["mast_rotation_joint/position"]->get_optional().value_or(99.0), 0.0, 1e-9);
  EXPECT_NEAR(
    state_map["lift_joint/position"]->get_optional().value_or(99.0), 0.0, 1e-9);

  // Feed [Encoder] and [Manip] telemetry from simulated ESP32.
  const std::string rx_lines =
    "[Encoder] L:60 RPM  R:-30 RPM\n"
    "[Manip] M:-27 L:250 S:90 V:1\n";
  ASSERT_EQ(::write(master_fd, rx_lines.data(), rx_lines.size()),
    static_cast<ssize_t>(rx_lines.size()));
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  ASSERT_EQ(component.read(now, dt), hardware_interface::return_type::OK);

  EXPECT_NEAR(
    state_map["left_wheel_joint/velocity"]->get_optional().value_or(0.0),
    grab_hardware::rpm_to_rad_per_sec(60), 1e-6);
  EXPECT_NEAR(
    state_map["right_wheel_joint/velocity"]->get_optional().value_or(0.0),
    grab_hardware::rpm_to_rad_per_sec(-30), 1e-6);
  EXPECT_NEAR(
    state_map["mast_rotation_joint/position"]->get_optional().value_or(0.0),
    grab_hardware::deg_to_rad(-27), 1e-6);
  EXPECT_NEAR(
    state_map["lift_joint/position"]->get_optional().value_or(0.0), 0.250, 1e-6);
  EXPECT_NEAR(
    state_map["suction_slide_joint/position"]->get_optional().value_or(0.0), 0.090, 1e-6);

  // Test /grab/vacuum/set service queues VAC 1 and write() flushes it over serial.
  auto client_node = std::make_shared<rclcpp::Node>("test_vacuum_client");
  auto client = client_node->create_client<std_srvs::srv::SetBool>("/grab/vacuum/set");
  ASSERT_TRUE(client->wait_for_service(std::chrono::seconds(2)));
  auto req = std::make_shared<std_srvs::srv::SetBool::Request>();
  req->data = true;
  auto future = client->async_send_request(req);
  ASSERT_EQ(
    rclcpp::spin_until_future_complete(client_node, future, std::chrono::seconds(2)),
    rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_TRUE(future.get()->success);

  ASSERT_EQ(component.write(now, dt), hardware_interface::return_type::OK);
  const std::string vac_tx = read_master();
  EXPECT_NE(vac_tx.find("VAC 1\n"), std::string::npos);

  // Wait past encoder_timeout_sec (0.10 s) with no encoder lines -> wheel velocities zeroed.
  std::this_thread::sleep_for(std::chrono::milliseconds(130));
  ASSERT_EQ(component.read(now, dt), hardware_interface::return_type::OK);
  EXPECT_NEAR(
    state_map["left_wheel_joint/velocity"]->get_optional().value_or(99.0), 0.0, 1e-9);
  EXPECT_NEAR(
    state_map["right_wheel_joint/velocity"]->get_optional().value_or(99.0), 0.0, 1e-9);

  ASSERT_EQ(component.deactivate().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE);
  ASSERT_EQ(component.cleanup().id(), lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED);
  ::close(master_fd);
}
#else
TEST(GrabSystemHardwareTest, MockModeLifecycleAndIntegration)
{
  const auto infos = hardware_interface::parse_control_resources_from_urdf(kMockRobotUrdf);
  ASSERT_EQ(infos.size(), 1U);

  grab_hardware::GrabSystemHardware hw;
  ASSERT_EQ(hw.on_init(infos[0]), hardware_interface::CallbackReturn::SUCCESS);

  auto state_ifaces = hw.export_state_interfaces();
  auto cmd_ifaces = hw.export_command_interfaces();
  EXPECT_EQ(state_ifaces.size(), 10U);
  EXPECT_EQ(cmd_ifaces.size(), 5U);

  std::unordered_map<std::string, hardware_interface::StateInterface *> state_map;
  for (auto & iface : state_ifaces) {
    state_map[iface.get_name()] = &iface;
  }
  std::unordered_map<std::string, hardware_interface::CommandInterface *> cmd_map;
  for (auto & iface : cmd_ifaces) {
    cmd_map[iface.get_name()] = &iface;
  }

  ASSERT_EQ(
    hw.on_configure(rclcpp_lifecycle::State()),
    hardware_interface::CallbackReturn::SUCCESS);
  ASSERT_EQ(
    hw.on_activate(rclcpp_lifecycle::State()),
    hardware_interface::CallbackReturn::SUCCESS);

  cmd_map["left_wheel_joint/velocity"]->set_value(2.5);
  cmd_map["right_wheel_joint/velocity"]->set_value(-1.5);
  cmd_map["mast_rotation_joint/position"]->set_value(0.75);
  cmd_map["lift_joint/position"]->set_value(0.18);
  cmd_map["suction_slide_joint/position"]->set_value(0.09);

  const rclcpp::Time now(0, 0, RCL_STEADY_TIME);
  const rclcpp::Duration dt = rclcpp::Duration::from_seconds(0.1);
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(hw.write(now, dt), hardware_interface::return_type::OK);
    ASSERT_EQ(hw.read(now, dt), hardware_interface::return_type::OK);
  }

  EXPECT_NEAR(state_map["left_wheel_joint/velocity"]->get_value(), 2.5, 1e-9);
  EXPECT_NEAR(state_map["right_wheel_joint/velocity"]->get_value(), -1.5, 1e-9);
  EXPECT_NEAR(state_map["left_wheel_joint/position"]->get_value(), 1.25, 1e-9);
  EXPECT_NEAR(state_map["right_wheel_joint/position"]->get_value(), -0.75, 1e-9);
  EXPECT_NEAR(state_map["mast_rotation_joint/position"]->get_value(), 0.75, 1e-9);
  EXPECT_NEAR(state_map["lift_joint/position"]->get_value(), 0.075, 1e-9);
  EXPECT_NEAR(state_map["suction_slide_joint/position"]->get_value(), 0.09, 1e-9);
  for (int i = 0; i < 10; ++i) {
    ASSERT_EQ(hw.write(now, dt), hardware_interface::return_type::OK);
    ASSERT_EQ(hw.read(now, dt), hardware_interface::return_type::OK);
  }
  EXPECT_NEAR(state_map["lift_joint/position"]->get_value(), 0.18, 1e-9);

  ASSERT_EQ(
    hw.on_deactivate(rclcpp_lifecycle::State()),
    hardware_interface::CallbackReturn::SUCCESS);
  EXPECT_NEAR(state_map["left_wheel_joint/velocity"]->get_value(), 0.0, 1e-9);
  EXPECT_NEAR(state_map["right_wheel_joint/velocity"]->get_value(), 0.0, 1e-9);
}

TEST(GrabSystemHardwareTest, RejectsInvalidConfiguration)
{
  auto infos = hardware_interface::parse_control_resources_from_urdf(kMockRobotUrdf);
  ASSERT_EQ(infos.size(), 1U);
  infos[0].hardware_parameters["use_mock_hardware"] = "invalid_bool";

  grab_hardware::GrabSystemHardware hw;
  EXPECT_EQ(hw.on_init(infos[0]), hardware_interface::CallbackReturn::ERROR);
}
#endif

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(new RclcppTestEnvironment());
  return RUN_ALL_TESTS();
}
