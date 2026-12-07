cmake_minimum_required(VERSION 3.20)
project(grab_perception)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(
  PROGRAMS
    scripts/dynamic_obstacle_tracker_node
    scripts/qr_decoder_node
    scripts/semantic_keepout_mapper_node
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY models
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_dynamic_obstacle_tracker test/test_dynamic_obstacle_tracker.py)
  ament_add_pytest_test(test_qr_decoder test/test_qr_decoder.py)
  ament_add_pytest_test(test_rack_export test/test_rack_export.py)
  ament_add_pytest_test(test_semantic_fusion test/test_semantic_fusion.py)
  ament_add_pytest_test(test_yolo_detector test/test_yolo_detector.py)
endif()

ament_package()
