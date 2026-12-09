cmake_minimum_required(VERSION 3.20)
project(grab_mission_manager)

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
    scripts/mission_manager_node
    scripts/unknown_warehouse_coordinator_node
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_mission_state_machine test/test_mission_state_machine.py)
  ament_add_pytest_test(test_command_parser test/test_command_parser.py)
  ament_add_pytest_test(test_rack_qr_sweep test/test_rack_qr_sweep.py)
  ament_add_pytest_test(test_unknown_mission_sm test/test_unknown_mission_sm.py)
  ament_add_pytest_test(
    test_visual_servo_and_batch_router test/test_visual_servo_and_batch_router.py
  )
endif()

ament_package()
