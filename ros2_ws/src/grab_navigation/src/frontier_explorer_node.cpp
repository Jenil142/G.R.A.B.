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

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav2_msgs/action/navigate_to_pose.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "slam_toolbox/srv/save_map.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2/utils.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"

namespace grab_navigation
{

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr int8_t kUnknownCell = -1;
constexpr int8_t kOccupiedThreshold = 50;
constexpr double kClusterSizeWeight = 0.15;
constexpr double kInitialSpinAngularVel = 0.65;
constexpr double kInitialSpinTimeoutSec = 14.0;
constexpr double kSlamServiceTimeoutSec = 5.0;
constexpr double kMapSaverCliTimeoutSec = 15.0;

enum class ExplorerState
{
  kWaitingForMapAndNav,
  kInitialScan,
  kSelectingFrontier,
  kNavigating,
  kSavingMap,
  kComplete
};

enum class SaveSubstate
{
  kIdle,
  kWaitingSlamService,
  kWaitingMapSaverCli,
  kDone
};

struct ExplorerConfig
{
  int min_frontier_size{6};
  int obstacle_clearance_cells{3};
  int min_explored_cells{400};
  int initial_scan_min_free_cells{2500};
  int consecutive_empty_checks{4};
  int max_blacklist_clears{1};
  double goal_timeout_sec{25.0};
  double blacklist_radius_m{0.50};
  double max_exploration_sec{600.0};
  std::string save_map_path;
  std::string map_frame{"map"};
  std::string base_frame{"base_footprint"};
  std::string map_topic{"/map"};
  std::string cmd_vel_topic{"/cmd_vel"};
};

struct RobotPose
{
  double x{0.0};
  double y{0.0};
  double yaw{0.0};
};

struct GridCell
{
  int x{0};
  int y{0};
};

struct FrontierCandidate
{
  double target_x{0.0};
  double target_y{0.0};
  double score{0.0};
  std::size_t size{0};
};

struct BlacklistEntry
{
  double x{0.0};
  double y{0.0};
};

double normalize_angle(double angle)
{
  while (angle > kPi) {
    angle -= kTwoPi;
  }
  while (angle < -kPi) {
    angle += kTwoPi;
  }
  return angle;
}

bool world_to_grid(
  const nav_msgs::msg::OccupancyGrid & map,
  double wx,
  double wy,
  int & gx,
  int & gy)
{
  const double res = static_cast<double>(map.info.resolution);
  if (res <= 0.0) {
    return false;
  }
  gx = static_cast<int>(std::floor((wx - map.info.origin.position.x) / res));
  gy = static_cast<int>(std::floor((wy - map.info.origin.position.y) / res));
  return gx >= 0 && gy >= 0 &&
         gx < static_cast<int>(map.info.width) &&
         gy < static_cast<int>(map.info.height);
}

std::pair<double, double> grid_to_world(
  const nav_msgs::msg::OccupancyGrid & map,
  int gx,
  int gy)
{
  const double res = static_cast<double>(map.info.resolution);
  const double wx = map.info.origin.position.x + (static_cast<double>(gx) + 0.5) * res;
  const double wy = map.info.origin.position.y + (static_cast<double>(gy) + 0.5) * res;
  return {wx, wy};
}

int count_free_cells(const nav_msgs::msg::OccupancyGrid & map)
{
  int count = 0;
  for (int8_t val : map.data) {
    if (val >= 0 && val < kOccupiedThreshold) {
      ++count;
    }
  }
  return count;
}

bool is_blacklisted(
  double wx,
  double wy,
  const std::vector<BlacklistEntry> & blacklist,
  double radius_m)
{
  const double radius_sq = radius_m * radius_m;
  for (const auto & entry : blacklist) {
    const double dx = wx - entry.x;
    const double dy = wy - entry.y;
    if (dx * dx + dy * dy <= radius_sq) {
      return true;
    }
  }
  return false;
}

std::vector<FrontierCandidate> detect_frontiers(
  const nav_msgs::msg::OccupancyGrid & map,
  const RobotPose & robot,
  const ExplorerConfig & cfg,
  const std::vector<BlacklistEntry> & blacklist)
{
  const int width = static_cast<int>(map.info.width);
  const int height = static_cast<int>(map.info.height);
  const std::size_t total = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  if (width <= 2 || height <= 2 || map.data.size() != total) {
    return {};
  }

  const int r = std::max(0, cfg.obstacle_clearance_cells);
  const int r_sq = r * r;
  std::vector<std::pair<int, int>> disk_offsets;
  disk_offsets.reserve(static_cast<std::size_t>((2 * r + 1) * (2 * r + 1)));
  for (int dy = -r; dy <= r; ++dy) {
    for (int dx = -r; dx <= r; ++dx) {
      if (dx * dx + dy * dy <= r_sq) {
        disk_offsets.emplace_back(dx, dy);
      }
    }
  }

  std::vector<uint8_t> near_obstacle(total, 0);
  for (int y = 0; y < height; ++y) {
    const int row_offset = y * width;
    for (int x = 0; x < width; ++x) {
      if (map.data[static_cast<std::size_t>(row_offset + x)] >= kOccupiedThreshold) {
        for (const auto & [dx, dy] : disk_offsets) {
          const int nx = x + dx;
          const int ny = y + dy;
          if (nx >= 0 && ny >= 0 && nx < width && ny < height) {
            near_obstacle[static_cast<std::size_t>(ny * width + nx)] = 1;
          }
        }
      }
    }
  }

  auto is_free_and_clear = [&](int gx, int gy) -> bool {
      if (gx < 0 || gy < 0 || gx >= width || gy >= height) {
        return false;
      }
      const std::size_t idx = static_cast<std::size_t>(gy * width + gx);
      const int8_t val = map.data[idx];
      return val >= 0 && val < kOccupiedThreshold && near_obstacle[idx] == 0;
    };

  constexpr int kDx4[4] = {1, -1, 0, 0};
  constexpr int kDy4[4] = {0, 0, 1, -1};

  std::vector<uint8_t> is_frontier(total, 0);
  for (int y = 1; y < height - 1; ++y) {
    for (int x = 1; x < width - 1; ++x) {
      if (!is_free_and_clear(x, y)) {
        continue;
      }
      for (int k = 0; k < 4; ++k) {
        const std::size_t nidx = static_cast<std::size_t>((y + kDy4[k]) * width + (x + kDx4[k]));
        if (map.data[nidx] == kUnknownCell) {
          is_frontier[static_cast<std::size_t>(y * width + x)] = 1;
          break;
        }
      }
    }
  }

  std::vector<uint8_t> visited(total, 0);
  std::vector<FrontierCandidate> candidates;
  std::queue<GridCell> bfs;

  for (int y = 1; y < height - 1; ++y) {
    for (int x = 1; x < width - 1; ++x) {
      const std::size_t start_idx = static_cast<std::size_t>(y * width + x);
      if (is_frontier[start_idx] == 0 || visited[start_idx] != 0) {
        continue;
      }

      std::vector<GridCell> cluster;
      visited[start_idx] = 1;
      bfs.push({x, y});

      while (!bfs.empty()) {
        const GridCell cur = bfs.front();
        bfs.pop();
        cluster.push_back(cur);

        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) {
              continue;
            }
            const int nx = cur.x + dx;
            const int ny = cur.y + dy;
            if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
              continue;
            }
            const std::size_t nidx = static_cast<std::size_t>(ny * width + nx);
            if (is_frontier[nidx] != 0 && visited[nidx] == 0) {
              visited[nidx] = 1;
              bfs.push({nx, ny});
            }
          }
        }
      }

      if (static_cast<int>(cluster.size()) < cfg.min_frontier_size) {
        continue;
      }

      double sum_x = 0.0;
      double sum_y = 0.0;
      for (const auto & cell : cluster) {
        const auto [wx, wy] = grid_to_world(map, cell.x, cell.y);
        sum_x += wx;
        sum_y += wy;
      }
      double target_x = sum_x / static_cast<double>(cluster.size());
      double target_y = sum_y / static_cast<double>(cluster.size());

      int cgx = 0;
      int cgy = 0;
      if (!world_to_grid(map, target_x, target_y, cgx, cgy) || !is_free_and_clear(cgx, cgy)) {
        double best_sq = std::numeric_limits<double>::max();
        for (const auto & cell : cluster) {
          const auto [wx, wy] = grid_to_world(map, cell.x, cell.y);
          const double dsq = (wx - target_x) * (wx - target_x) +
            (wy - target_y) * (wy - target_y);
          if (dsq < best_sq) {
            best_sq = dsq;
            cgx = cell.x;
            cgy = cell.y;
          }
        }
        std::tie(target_x, target_y) = grid_to_world(map, cgx, cgy);
      }

      // Nudge target slightly toward the robot into free cleared space so Nav2
      // footprint inflation does not sit directly on the unknown boundary.
      const double vx = robot.x - target_x;
      const double vy = robot.y - target_y;
      const double dist_to_robot = std::hypot(vx, vy);
      if (dist_to_robot > 0.25) {
        const double ux = vx / dist_to_robot;
        const double uy = vy / dist_to_robot;
        for (double step_m : {0.15, 0.10}) {
          const double sx = target_x + ux * step_m;
          const double sy = target_y + uy * step_m;
          int sgx = 0;
          int sgy = 0;
          if (world_to_grid(map, sx, sy, sgx, sgy) && is_free_and_clear(sgx, sgy)) {
            target_x = sx;
            target_y = sy;
            break;
          }
        }
      }

      if (is_blacklisted(target_x, target_y, blacklist, cfg.blacklist_radius_m)) {
        continue;
      }

      const double final_dist = std::hypot(target_x - robot.x, target_y - robot.y);
      const double score = final_dist - kClusterSizeWeight * static_cast<double>(cluster.size());
      candidates.push_back({target_x, target_y, score, cluster.size()});
    }
  }

  std::sort(
    candidates.begin(),
    candidates.end(),
    [](const FrontierCandidate & a, const FrontierCandidate & b) {
      return a.score < b.score;
    });

  return candidates;
}

}  // namespace

class FrontierExplorerNode : public rclcpp::Node
{
public:
  using NavigateToPose = nav2_msgs::action::NavigateToPose;
  using GoalHandleNav = rclcpp_action::ClientGoalHandle<NavigateToPose>;

  explicit FrontierExplorerNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : Node("frontier_explorer", options)
  {
    cfg_.min_frontier_size = declare_parameter<int>("min_frontier_size", 6);
    cfg_.obstacle_clearance_cells = declare_parameter<int>("obstacle_clearance_cells", 3);
    cfg_.goal_timeout_sec = declare_parameter<double>("goal_timeout_sec", 25.0);
    cfg_.blacklist_radius_m = declare_parameter<double>("blacklist_radius_m", 0.50);
    cfg_.save_map_path = declare_parameter<std::string>("save_map_path", "");
    cfg_.max_exploration_sec = declare_parameter<double>("max_exploration_sec", 600.0);
    cfg_.min_explored_cells = declare_parameter<int>("min_explored_cells", 400);
    cfg_.initial_scan_min_free_cells =
      declare_parameter<int>("initial_scan_min_free_cells", 2500);
    cfg_.consecutive_empty_checks = declare_parameter<int>("consecutive_empty_checks", 4);
    cfg_.max_blacklist_clears = declare_parameter<int>("max_blacklist_clears", 1);
    cfg_.map_frame = declare_parameter<std::string>("map_frame", "map");
    cfg_.base_frame = declare_parameter<std::string>("base_frame", "base_footprint");
    cfg_.map_topic = declare_parameter<std::string>("map_topic", "/map");
    cfg_.cmd_vel_topic = declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");

    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_, this);

    auto map_qos = rclcpp::QoS(rclcpp::KeepLast(1)).transient_local().reliable();
    map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      cfg_.map_topic,
      map_qos,
      [this](const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
        latest_map_ = msg;
        ++map_msg_count_;
      });

    cmd_vel_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(cfg_.cmd_vel_topic, 10);

    auto status_qos = rclcpp::QoS(rclcpp::KeepLast(1)).transient_local().reliable();
    status_pub_ = create_publisher<std_msgs::msg::String>(
      "/frontier_explorer/status", status_qos);

    nav_client_ = rclcpp_action::create_client<NavigateToPose>(this, "/navigate_to_pose");
    save_map_client_ = create_client<slam_toolbox::srv::SaveMap>("/slam_toolbox/save_map");

    timer_ = create_wall_timer(
      std::chrono::milliseconds(200),
      std::bind(&FrontierExplorerNode::step, this));

    RCLCPP_INFO(
      get_logger(),
      "FrontierExplorerNode initialized (min_frontier_size=%d, clearance=%d cells, "
      "goal_timeout=%.1fs, blacklist_radius=%.2fm, max_exploration=%.1fs, save_map_path='%s')",
      cfg_.min_frontier_size,
      cfg_.obstacle_clearance_cells,
      cfg_.goal_timeout_sec,
      cfg_.blacklist_radius_m,
      cfg_.max_exploration_sec,
      cfg_.save_map_path.c_str());
  }

  ~FrontierExplorerNode() override
  {
    if (map_saver_pid_ > 0) {
      kill(map_saver_pid_, SIGTERM);
      int status = 0;
      waitpid(map_saver_pid_, &status, 0);
      map_saver_pid_ = -1;
    }
  }

private:
  void publish_cmd_vel(double linear_x, double angular_z)
  {
    geometry_msgs::msg::TwistStamped msg;
    msg.header.stamp = now();
    msg.header.frame_id = cfg_.base_frame;
    msg.twist.linear.x = linear_x;
    msg.twist.angular.z = angular_z;
    cmd_vel_pub_->publish(msg);
  }

  void publish_status(const std::string & text)
  {
    std_msgs::msg::String msg;
    msg.data = text;
    status_pub_->publish(msg);
  }

  std::optional<RobotPose> lookup_robot_pose()
  {
    try {
      const auto tf = tf_buffer_->lookupTransform(
        cfg_.map_frame, cfg_.base_frame, tf2::TimePointZero);
      RobotPose pose;
      pose.x = tf.transform.translation.x;
      pose.y = tf.transform.translation.y;
      pose.yaw = tf2::getYaw(tf.transform.rotation);
      return pose;
    } catch (const tf2::TransformException &) {
      return std::nullopt;
    }
  }

  void add_blacklist(double x, double y)
  {
    blacklist_.push_back({x, y});
  }

  void cancel_active_goal()
  {
    if (active_goal_handle_) {
      nav_client_->async_cancel_goal(active_goal_handle_);
      active_goal_handle_.reset();
    }
  }

  void begin_map_save()
  {
    cancel_active_goal();
    publish_cmd_vel(0.0, 0.0);
    state_ = ExplorerState::kSavingMap;
    save_substate_ = SaveSubstate::kIdle;
  }

  void step()
  {
    if (state_ == ExplorerState::kComplete) {
      return;
    }

    const rclcpp::Time current_time = now();
    if (current_time.nanoseconds() == 0) {
      return;
    }

    if (state_ == ExplorerState::kSavingMap) {
      step_saving_map(current_time);
      return;
    }

    if (state_ == ExplorerState::kWaitingForMapAndNav) {
      if (!latest_map_) {
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000, "Waiting for /map...");
        return;
      }
      const auto pose = lookup_robot_pose();
      if (!pose.has_value()) {
        RCLCPP_INFO_THROTTLE(
          get_logger(), *get_clock(), 5000, "Waiting for TF %s -> %s...",
          cfg_.map_frame.c_str(), cfg_.base_frame.c_str());
        return;
      }
      if (!nav_client_->action_server_is_ready()) {
        RCLCPP_INFO_THROTTLE(
          get_logger(), *get_clock(), 5000, "Waiting for /navigate_to_pose action server...");
        return;
      }

      exploration_start_time_ = current_time;
      const int free_cells = count_free_cells(*latest_map_);
      if (free_cells < cfg_.initial_scan_min_free_cells || map_msg_count_ < 2) {
        state_ = ExplorerState::kInitialScan;
        spin_start_time_ = current_time;
        spin_prev_yaw_ = pose->yaw;
        spin_accumulated_yaw_ = 0.0;
        publish_status("INITIAL_SCAN");
        RCLCPP_INFO(
          get_logger(),
          "Starting initial 360-degree seed scan (free_cells=%d, map_msgs=%zu)",
          free_cells,
          map_msg_count_);
      } else {
        state_ = ExplorerState::kSelectingFrontier;
        settle_until_ = current_time;
        publish_status("EXPLORING");
        RCLCPP_INFO(
          get_logger(),
          "Map already seeded (free_cells=%d). Starting frontier exploration.",
          free_cells);
      }
      return;
    }

    const double elapsed_total = (current_time - exploration_start_time_).seconds();
    if (elapsed_total >= cfg_.max_exploration_sec) {
      RCLCPP_WARN(
        get_logger(),
        "Reached max_exploration_sec (%.1fs). Saving map and finishing.",
        cfg_.max_exploration_sec);
      begin_map_save();
      return;
    }

    if (state_ == ExplorerState::kInitialScan) {
      step_initial_scan(current_time);
      return;
    }

    if (state_ == ExplorerState::kSelectingFrontier) {
      step_selecting_frontier(current_time);
      return;
    }

    if (state_ == ExplorerState::kNavigating) {
      step_navigating(current_time);
    }
  }

  void step_initial_scan(const rclcpp::Time & current_time)
  {
    const auto pose = lookup_robot_pose();
    if (pose.has_value()) {
      const double dyaw = normalize_angle(pose->yaw - spin_prev_yaw_);
      spin_accumulated_yaw_ += std::abs(dyaw);
      spin_prev_yaw_ = pose->yaw;
    }

    const double spin_elapsed = (current_time - spin_start_time_).seconds();
    if (spin_accumulated_yaw_ >= kTwoPi || spin_elapsed >= kInitialSpinTimeoutSec) {
      publish_cmd_vel(0.0, 0.0);
      state_ = ExplorerState::kSelectingFrontier;
      settle_until_ = current_time + rclcpp::Duration::from_seconds(1.2);
      publish_status("EXPLORING");
      RCLCPP_INFO(
        get_logger(),
        "Initial seed scan complete (rotated=%.2f rad in %.1fs).",
        spin_accumulated_yaw_,
        spin_elapsed);
      return;
    }

    publish_cmd_vel(0.0, kInitialSpinAngularVel);
  }

  void step_selecting_frontier(const rclcpp::Time & current_time)
  {
    if (current_time < settle_until_) {
      return;
    }
    if (!latest_map_) {
      return;
    }

    const auto pose = lookup_robot_pose();
    if (!pose.has_value()) {
      return;
    }

    const int free_cells = count_free_cells(*latest_map_);
    const auto candidates = detect_frontiers(*latest_map_, *pose, cfg_, blacklist_);

    if (candidates.empty()) {
      if (!blacklist_.empty() && blacklist_clears_ < cfg_.max_blacklist_clears) {
        ++blacklist_clears_;
        empty_checks_ = 0;
        RCLCPP_INFO(
          get_logger(),
          "No frontiers found with blacklist (%zu entries). Clearing (%d/%d) to retry.",
          blacklist_.size(),
          blacklist_clears_,
          cfg_.max_blacklist_clears);
        blacklist_.clear();
        settle_until_ = current_time + rclcpp::Duration::from_seconds(1.0);
        return;
      }

      ++empty_checks_;
      settle_until_ = current_time + rclcpp::Duration::from_seconds(1.0);
      RCLCPP_INFO(
        get_logger(),
        "No valid frontiers found (%d/%d checks, free_cells=%d, blacklisted=%zu).",
        empty_checks_,
        cfg_.consecutive_empty_checks,
        free_cells,
        blacklist_.size());
      if (empty_checks_ >= cfg_.consecutive_empty_checks) {
        if (free_cells >= cfg_.min_explored_cells) {
          RCLCPP_INFO(
            get_logger(),
            "Exploration complete with %d mapped free cells. Starting map save.",
            free_cells);
          begin_map_save();
        } else if (recovery_spins_ < 1) {
          ++recovery_spins_;
          empty_checks_ = 0;
          RCLCPP_INFO(
            get_logger(),
            "Frontiers empty with %d free cells (need %d). Running recovery scan.",
            free_cells,
            cfg_.min_explored_cells);
          state_ = ExplorerState::kInitialScan;
          spin_start_time_ = current_time;
          spin_prev_yaw_ = pose->yaw;
          spin_accumulated_yaw_ = 0.0;
        } else {
          RCLCPP_WARN(
            get_logger(),
            "Frontiers exhausted with %d free cells after recovery scan. Starting map save.",
            free_cells);
          begin_map_save();
        }
      }
      return;
    }

    empty_checks_ = 0;
    const auto & best = candidates.front();
    send_frontier_goal(best, *pose, current_time);
  }

  void send_frontier_goal(
    const FrontierCandidate & target,
    const RobotPose & robot,
    const rclcpp::Time & current_time)
  {
    NavigateToPose::Goal goal_msg;
    goal_msg.pose.header.frame_id = cfg_.map_frame;
    goal_msg.pose.header.stamp = rclcpp::Time(0, 0, RCL_ROS_TIME);
    goal_msg.pose.pose.position.x = target.target_x;
    goal_msg.pose.pose.position.y = target.target_y;
    goal_msg.pose.pose.position.z = 0.0;

    const double heading = std::atan2(target.target_y - robot.y, target.target_x - robot.x);
    goal_msg.pose.pose.orientation.x = 0.0;
    goal_msg.pose.pose.orientation.y = 0.0;
    goal_msg.pose.pose.orientation.z = std::sin(0.5 * heading);
    goal_msg.pose.pose.orientation.w = std::cos(0.5 * heading);

    active_target_ = target;
    goal_sent_time_ = current_time;
    goal_finished_ = false;
    goal_succeeded_ = false;
    active_goal_handle_.reset();
    ++goal_seq_;
    const std::uint64_t this_seq = goal_seq_;

    rclcpp_action::Client<NavigateToPose>::SendGoalOptions options;
    options.goal_response_callback =
      [this, this_seq](const GoalHandleNav::SharedPtr & handle) {
        if (this_seq != goal_seq_) {
          return;
        }
        if (!handle) {
          RCLCPP_WARN(get_logger(), "Nav2 rejected frontier goal.");
          goal_succeeded_ = false;
          goal_finished_ = true;
          return;
        }
        active_goal_handle_ = handle;
      };

    options.result_callback =
      [this, this_seq](const GoalHandleNav::WrappedResult & result) {
        if (this_seq != goal_seq_) {
          return;
        }
        active_goal_handle_.reset();
        goal_succeeded_ = (result.code == rclcpp_action::ResultCode::SUCCEEDED);
        goal_finished_ = true;
        RCLCPP_INFO(
          get_logger(),
          "Frontier goal (%.2f, %.2f) finished with code=%d.",
          active_target_.target_x,
          active_target_.target_y,
          static_cast<int>(result.code));
      };

    nav_client_->async_send_goal(goal_msg, options);
    state_ = ExplorerState::kNavigating;

    RCLCPP_INFO(
      get_logger(),
      "Dispatched frontier goal #%zu -> (%.2f, %.2f) [size=%zu, score=%.2f]",
      static_cast<std::size_t>(this_seq),
      target.target_x,
      target.target_y,
      target.size,
      target.score);
  }

  void step_navigating(const rclcpp::Time & current_time)
  {
    if (goal_finished_) {
      add_blacklist(active_target_.target_x, active_target_.target_y);
      const double pause_sec = goal_succeeded_ ? 1.2 : 0.3;
      settle_until_ = current_time + rclcpp::Duration::from_seconds(pause_sec);
      state_ = ExplorerState::kSelectingFrontier;
      return;
    }

    const double elapsed = (current_time - goal_sent_time_).seconds();
    if (elapsed >= cfg_.goal_timeout_sec) {
      RCLCPP_WARN(
        get_logger(),
        "Frontier goal (%.2f, %.2f) timed out after %.1fs. Blacklisting.",
        active_target_.target_x,
        active_target_.target_y,
        elapsed);
      cancel_active_goal();
      add_blacklist(active_target_.target_x, active_target_.target_y);
      settle_until_ = current_time + rclcpp::Duration::from_seconds(0.5);
      state_ = ExplorerState::kSelectingFrontier;
    }
  }

  void start_map_saver_cli(const rclcpp::Time & current_time)
  {
    const pid_t pid = fork();
    if (pid == 0) {
      std::vector<std::string> args = {
        "ros2", "run", "nav2_map_server", "map_saver_cli",
        "-f", cfg_.save_map_path,
        "--ros-args",
        "-p", "map_subscribe_transient_local:=true"
      };
      std::vector<char *> argv;
      argv.reserve(args.size() + 1);
      for (auto & arg : args) {
        argv.push_back(arg.data());
      }
      argv.push_back(nullptr);
      execvp("ros2", argv.data());
      _exit(127);
    }

    if (pid > 0) {
      map_saver_pid_ = pid;
      save_step_start_time_ = current_time;
      save_substate_ = SaveSubstate::kWaitingMapSaverCli;
      RCLCPP_INFO(
        get_logger(),
        "Launched nav2_map_server map_saver_cli (pid=%d) for '%s'.",
        static_cast<int>(pid),
        cfg_.save_map_path.c_str());
    } else {
      RCLCPP_ERROR(get_logger(), "fork() failed for map_saver_cli.");
      finish_exploration();
    }
  }

  void step_saving_map(const rclcpp::Time & current_time)
  {
    if (save_substate_ == SaveSubstate::kIdle) {
      if (cfg_.save_map_path.empty()) {
        RCLCPP_INFO(
          get_logger(),
          "save_map_path is empty; skipping disk map save.");
        finish_exploration();
        return;
      }

      const std::filesystem::path target_path(cfg_.save_map_path);
      if (target_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(target_path.parent_path(), ec);
        if (ec) {
          RCLCPP_WARN(
            get_logger(),
            "Failed to create map parent directory '%s': %s",
            target_path.parent_path().c_str(),
            ec.message().c_str());
        }
      }

      if (save_map_client_->service_is_ready()) {
        auto request = std::make_shared<slam_toolbox::srv::SaveMap::Request>();
        request->name.data = cfg_.save_map_path;
        slam_save_done_ = false;
        save_map_client_->async_send_request(
          request,
          [this](rclcpp::Client<slam_toolbox::srv::SaveMap>::SharedFuture future) {
            const auto resp = future.get();
            RCLCPP_INFO(
              get_logger(),
              "/slam_toolbox/save_map returned result=%u",
              static_cast<unsigned int>(resp->result));
            slam_save_done_ = true;
          });
        save_step_start_time_ = current_time;
        save_substate_ = SaveSubstate::kWaitingSlamService;
      } else {
        RCLCPP_WARN(
          get_logger(),
          "/slam_toolbox/save_map not available; proceeding directly to map_saver_cli.");
        start_map_saver_cli(current_time);
      }
      return;
    }

    if (save_substate_ == SaveSubstate::kWaitingSlamService) {
      const double elapsed = (current_time - save_step_start_time_).seconds();
      if (slam_save_done_ || elapsed >= kSlamServiceTimeoutSec) {
        if (!slam_save_done_) {
          RCLCPP_WARN(
            get_logger(),
            "/slam_toolbox/save_map timed out after %.1fs; running map_saver_cli.",
            elapsed);
        }
        start_map_saver_cli(current_time);
      }
      return;
    }

    if (save_substate_ == SaveSubstate::kWaitingMapSaverCli) {
      int status = 0;
      const pid_t ret = waitpid(map_saver_pid_, &status, WNOHANG);
      if (ret == map_saver_pid_) {
        map_saver_pid_ = -1;
        RCLCPP_INFO(
          get_logger(),
          "map_saver_cli exited (status=%d).",
          WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        finish_exploration();
        return;
      }

      const double elapsed = (current_time - save_step_start_time_).seconds();
      if (elapsed >= kMapSaverCliTimeoutSec) {
        RCLCPP_WARN(
          get_logger(),
          "map_saver_cli timed out after %.1fs; terminating child process.",
          elapsed);
        kill(map_saver_pid_, SIGTERM);
        waitpid(map_saver_pid_, &status, 0);
        map_saver_pid_ = -1;
        finish_exploration();
      }
    }
  }

  void finish_exploration()
  {
    publish_cmd_vel(0.0, 0.0);
    bool map_ok = true;
    if (!cfg_.save_map_path.empty()) {
      const std::string yaml_file = cfg_.save_map_path + ".yaml";
      const std::string pgm_file = cfg_.save_map_path + ".pgm";
      std::error_code yaml_ec;
      std::error_code pgm_ec;
      const bool yaml_ok =
        std::filesystem::is_regular_file(yaml_file, yaml_ec) &&
        !yaml_ec &&
        std::filesystem::file_size(yaml_file, yaml_ec) > 0 &&
        !yaml_ec;
      const bool pgm_ok =
        std::filesystem::is_regular_file(pgm_file, pgm_ec) &&
        !pgm_ec &&
        std::filesystem::file_size(pgm_file, pgm_ec) > 0 &&
        !pgm_ec;
      map_ok = yaml_ok && pgm_ok;
      RCLCPP_INFO(
        get_logger(),
        "Map files verification: yaml=%s (%s), pgm=%s (%s)",
        yaml_file.c_str(),
        yaml_ok ? "OK" : "MISSING_OR_EMPTY",
        pgm_file.c_str(),
        pgm_ok ? "OK" : "MISSING_OR_EMPTY");
    }

    if (map_ok) {
      publish_status("EXPLORATION_COMPLETE_MAP_SAVED");
      RCLCPP_INFO(get_logger(), "EXPLORATION_COMPLETE_MAP_SAVED");
    } else {
      publish_status("EXPLORATION_COMPLETE_MAP_FAILED");
      RCLCPP_ERROR(
        get_logger(),
        "EXPLORATION_COMPLETE_MAP_FAILED: required .yaml/.pgm map files missing or empty");
    }
    save_substate_ = SaveSubstate::kDone;
    state_ = ExplorerState::kComplete;
    timer_->cancel();
  }

  ExplorerConfig cfg_;
  ExplorerState state_{ExplorerState::kWaitingForMapAndNav};
  SaveSubstate save_substate_{SaveSubstate::kIdle};

  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp_action::Client<NavigateToPose>::SharedPtr nav_client_;
  rclcpp::Client<slam_toolbox::srv::SaveMap>::SharedPtr save_map_client_;
  rclcpp::TimerBase::SharedPtr timer_;

  nav_msgs::msg::OccupancyGrid::SharedPtr latest_map_;
  std::size_t map_msg_count_{0};
  std::vector<BlacklistEntry> blacklist_;

  rclcpp::Time exploration_start_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time settle_until_{0, 0, RCL_ROS_TIME};
  rclcpp::Time spin_start_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time goal_sent_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time save_step_start_time_{0, 0, RCL_ROS_TIME};

  double spin_prev_yaw_{0.0};
  double spin_accumulated_yaw_{0.0};
  int empty_checks_{0};
  int blacklist_clears_{0};
  int recovery_spins_{0};

  FrontierCandidate active_target_;
  GoalHandleNav::SharedPtr active_goal_handle_;
  std::uint64_t goal_seq_{0};
  bool goal_finished_{false};
  bool goal_succeeded_{false};

  bool slam_save_done_{false};
  pid_t map_saver_pid_{-1};
};

}  // namespace grab_navigation

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<grab_navigation::FrontierExplorerNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
