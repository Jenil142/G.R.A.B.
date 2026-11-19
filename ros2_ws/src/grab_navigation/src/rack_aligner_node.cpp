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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "geometry_msgs/msg/twist_stamped.hpp"
#include "grab_interfaces/action/align_to_rack.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"

namespace grab_navigation
{

struct ScanEstimate
{
  bool valid{false};
  float standoff_m{0.0F};
  float yaw_error_rad{0.0F};
};

class RackAlignerNode : public rclcpp::Node
{
public:
  using AlignToRack = grab_interfaces::action::AlignToRack;
  using GoalHandleAlignToRack = rclcpp_action::ServerGoalHandle<AlignToRack>;

  explicit RackAlignerNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : Node("rack_aligner", options)
  {
    declare_parameter<std::string>("scan_topic", "/scan");
    declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");
    declare_parameter<std::string>("base_frame_id", "base_footprint");
    declare_parameter<double>("kp_linear", 0.80);
    declare_parameter<double>("kp_angular", 1.80);
    declare_parameter<double>("max_linear_vel", 0.12);
    declare_parameter<double>("max_angular_vel", 0.40);
    declare_parameter<double>("front_half_angle_rad", 0.85);
    declare_parameter<double>("min_scan_range_m", 0.12);
    declare_parameter<double>("max_scan_range_m", 2.20);

    const auto scan_topic = get_parameter("scan_topic").as_string();
    const auto cmd_vel_topic = get_parameter("cmd_vel_topic").as_string();

    cmd_vel_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(cmd_vel_topic, 10);
    scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
      scan_topic,
      rclcpp::SensorDataQoS(),
      [this](const sensor_msgs::msg::LaserScan::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(scan_mutex_);
        latest_scan_ = msg;
      });

    action_server_ = rclcpp_action::create_server<AlignToRack>(
      this,
      "/grab/align_to_rack",
      [this](
        const rclcpp_action::GoalUUID &,
        std::shared_ptr<const AlignToRack::Goal> goal) {
        RCLCPP_INFO(
          get_logger(),
          "Received AlignToRack request for rack '%s' (target_standoff=%.3f m)",
          goal->rack_id.c_str(),
          goal->target_standoff_m);
        return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      },
      [this](const std::shared_ptr<GoalHandleAlignToRack>) {
        RCLCPP_INFO(get_logger(), "Canceling active AlignToRack goal");
        return rclcpp_action::CancelResponse::ACCEPT;
      },
      [this](const std::shared_ptr<GoalHandleAlignToRack> goal_handle) {
        std::thread{std::bind(&RackAlignerNode::execute, this, std::placeholders::_1), goal_handle}
        .detach();
      });

    RCLCPP_INFO(get_logger(), "rack_aligner action server ready on /grab/align_to_rack");
  }

private:
  void publish_cmd_vel(double linear_x, double angular_z)
  {
    geometry_msgs::msg::TwistStamped msg;
    msg.header.stamp = now();
    msg.header.frame_id = get_parameter("base_frame_id").as_string();
    msg.twist.linear.x = linear_x;
    msg.twist.angular.z = angular_z;
    cmd_vel_pub_->publish(msg);
  }

  ScanEstimate estimate_rack_pose(const sensor_msgs::msg::LaserScan & scan)
  {
    ScanEstimate est;
    const double half_angle = get_parameter("front_half_angle_rad").as_double();
    const double r_min = std::max(
      static_cast<double>(scan.range_min),
      get_parameter("min_scan_range_m").as_double());
    const double r_max = std::min(
      static_cast<double>(scan.range_max),
      get_parameter("max_scan_range_m").as_double());

    std::vector<std::pair<double, double>> front_points;
    front_points.reserve(scan.ranges.size());

    for (std::size_t i = 0; i < scan.ranges.size(); ++i) {
      const double r = static_cast<double>(scan.ranges[i]);
      if (!std::isfinite(r) || r < r_min || r > r_max) {
        continue;
      }
      const double angle = static_cast<double>(scan.angle_min) +
        static_cast<double>(i) * static_cast<double>(scan.angle_increment);
      if (std::abs(angle) > half_angle) {
        continue;
      }
      const double px = r * std::cos(angle);
      const double py = r * std::sin(angle);
      if (px > 0.05 && std::abs(py) <= 0.80) {
        front_points.emplace_back(px, py);
      }
    }

    if (front_points.empty()) {
      return est;
    }

    std::vector<double> xs;
    xs.reserve(front_points.size());
    for (const auto & pt : front_points) {
      xs.push_back(pt.first);
    }
    std::sort(xs.begin(), xs.end());
    const double min_x = xs.front();

    std::vector<std::pair<double, double>> front_face;
    std::vector<std::pair<double, double>> left_cluster;
    std::vector<std::pair<double, double>> right_cluster;

    for (const auto & pt : front_points) {
      if (pt.first <= min_x + 0.14) {
        front_face.push_back(pt);
        if (pt.second >= 0.08) {
          left_cluster.push_back(pt);
        } else if (pt.second <= -0.08) {
          right_cluster.push_back(pt);
        }
      }
    }

    if (front_face.empty()) {
      return est;
    }

    est.valid = true;

    if (!left_cluster.empty() && !right_cluster.empty()) {
      double sum_x = 0.0;
      for (const auto & pt : front_face) {
        sum_x += pt.first;
      }
      est.standoff_m = static_cast<float>(sum_x / static_cast<double>(front_face.size()));

      double left_x = 0.0;
      double left_y = 0.0;
      for (const auto & pt : left_cluster) {
        left_x += pt.first;
        left_y += pt.second;
      }
      left_x /= static_cast<double>(left_cluster.size());
      left_y /= static_cast<double>(left_cluster.size());

      double right_x = 0.0;
      double right_y = 0.0;
      for (const auto & pt : right_cluster) {
        right_x += pt.first;
        right_y += pt.second;
      }
      right_x /= static_cast<double>(right_cluster.size());
      right_y /= static_cast<double>(right_cluster.size());

      const double dy = left_y - right_y;
      const double dx = left_x - right_x;
      if (std::abs(dy) > 1e-4) {
        est.yaw_error_rad = static_cast<float>(-std::atan2(dx, dy));
        return est;
      }
    }

    double sum_x = 0.0;
    for (const auto & pt : front_face) {
      sum_x += pt.first;
    }
    est.standoff_m = static_cast<float>(sum_x / static_cast<double>(front_face.size()));
    est.yaw_error_rad = 0.0F;
    return est;
  }

  void execute(const std::shared_ptr<GoalHandleAlignToRack> goal_handle)
  {
    const auto goal = goal_handle->get_goal();
    const float target_standoff =
      (goal->target_standoff_m > 0.05F) ? goal->target_standoff_m : 0.45F;
    const float dist_tol =
      (goal->distance_tolerance_m > 0.001F) ? goal->distance_tolerance_m : 0.02F;
    const float yaw_tol =
      (goal->yaw_tolerance_rad > 0.001F) ? goal->yaw_tolerance_rad : 0.03F;
    const double timeout_sec =
      (goal->timeout_sec > 0.5F) ? static_cast<double>(goal->timeout_sec) : 15.0;

    const double kp_lin = get_parameter("kp_linear").as_double();
    const double kp_ang = get_parameter("kp_angular").as_double();
    const double max_v = get_parameter("max_linear_vel").as_double();
    const double max_w = get_parameter("max_angular_vel").as_double();

    auto feedback = std::make_shared<AlignToRack::Feedback>();
    auto result = std::make_shared<AlignToRack::Result>();

    rclcpp::Rate rate(20.0);
    const auto start_time = now();
    int settled_cycles = 0;

    while (rclcpp::ok()) {
      if (goal_handle->is_canceling()) {
        publish_cmd_vel(0.0, 0.0);
        result->success = false;
        result->message = "AlignToRack canceled by client";
        goal_handle->canceled(result);
        return;
      }

      if ((now() - start_time).seconds() > timeout_sec) {
        publish_cmd_vel(0.0, 0.0);
        result->success = false;
        result->final_standoff_error_m = feedback->standoff_error_m;
        result->final_yaw_error_rad = feedback->yaw_error_rad;
        result->message = "AlignToRack timed out before reaching tolerance";
        goal_handle->abort(result);
        return;
      }

      sensor_msgs::msg::LaserScan::SharedPtr scan_msg;
      {
        std::lock_guard<std::mutex> lock(scan_mutex_);
        scan_msg = latest_scan_;
      }

      if (!scan_msg) {
        feedback->phase = "ACQUIRING_SCAN";
        goal_handle->publish_feedback(feedback);
        rate.sleep();
        continue;
      }

      const auto est = estimate_rack_pose(*scan_msg);
      if (!est.valid) {
        publish_cmd_vel(0.0, 0.0);
        feedback->phase = "ACQUIRING_SCAN";
        goal_handle->publish_feedback(feedback);
        rate.sleep();
        continue;
      }

      const float standoff_err = est.standoff_m - target_standoff;
      const float yaw_err = est.yaw_error_rad;

      feedback->current_standoff_m = est.standoff_m;
      feedback->standoff_error_m = standoff_err;
      feedback->yaw_error_rad = yaw_err;

      if (std::abs(standoff_err) <= dist_tol && std::abs(yaw_err) <= yaw_tol) {
        publish_cmd_vel(0.0, 0.0);
        feedback->phase = "SETTLED";
        goal_handle->publish_feedback(feedback);
        ++settled_cycles;
        if (settled_cycles >= 3) {
          result->success = true;
          result->final_standoff_error_m = standoff_err;
          result->final_yaw_error_rad = yaw_err;
          result->message = "Aligned to rack within distance and yaw tolerances";
          goal_handle->succeed(result);
          RCLCPP_INFO(
            get_logger(),
            "AlignToRack succeeded (standoff_err=%.4f m, yaw_err=%.4f rad)",
            standoff_err,
            yaw_err);
          return;
        }
        rate.sleep();
        continue;
      }

      settled_cycles = 0;
      double cmd_v = 0.0;
      double cmd_w = std::clamp(kp_ang * static_cast<double>(yaw_err), -max_w, max_w);

      if (std::abs(yaw_err) > 3.0F * yaw_tol) {
        feedback->phase = "ALIGNING_YAW";
        cmd_v = 0.0;
      } else {
        feedback->phase = "ADJUSTING_STANDOFF";
        cmd_v = std::clamp(kp_lin * static_cast<double>(standoff_err), -max_v, max_v);
      }

      publish_cmd_vel(cmd_v, cmd_w);
      goal_handle->publish_feedback(feedback);
      rate.sleep();
    }
  }

  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_vel_pub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp_action::Server<AlignToRack>::SharedPtr action_server_;
  std::mutex scan_mutex_;
  sensor_msgs::msg::LaserScan::SharedPtr latest_scan_;
};

}  // namespace grab_navigation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<grab_navigation::RackAlignerNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
