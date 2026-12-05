cmake_minimum_required(VERSION 3.20)
project(grab_navigation)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(slam_toolbox REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(grab_interfaces REQUIRED)

add_executable(rack_aligner_node src/rack_aligner_node.cpp)
target_link_libraries(rack_aligner_node PUBLIC
  rclcpp::rclcpp
  rclcpp_action::rclcpp_action
  ${geometry_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${grab_interfaces_TARGETS}
)

add_executable(frontier_explorer_node src/frontier_explorer_node.cpp)
target_link_libraries(frontier_explorer_node PUBLIC
  rclcpp::rclcpp
  rclcpp_action::rclcpp_action
  tf2::tf2
  tf2_ros::tf2_ros
  tf2_geometry_msgs::tf2_geometry_msgs
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${nav2_msgs_TARGETS}
  ${std_msgs_TARGETS}
  slam_toolbox::slam_toolbox__rosidl_typesupport_cpp
)

install(
  TARGETS
    rack_aligner_node
    frontier_explorer_node
  DESTINATION lib/${PROJECT_NAME}
)

install(
  PROGRAMS scripts/save_slam_map.sh scripts/generate_keepout_mask.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY behavior_trees config launch maps rviz scripts
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_nav_config test/test_nav_config.py)
endif()

ament_package()
