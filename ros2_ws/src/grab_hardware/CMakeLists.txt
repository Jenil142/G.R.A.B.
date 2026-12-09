cmake_minimum_required(VERSION 3.20)
project(grab_hardware)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)

function(grab_hw_check_compile var_name cpp_body)
  set(probe_dir "${CMAKE_CURRENT_BINARY_DIR}/cmake_probes/${var_name}")
  file(MAKE_DIRECTORY "${probe_dir}")
  file(WRITE "${probe_dir}/CMakeLists.txt"
    "cmake_minimum_required(VERSION 3.20)\n"
    "project(probe_${var_name} LANGUAGES C CXX)\n"
    "set(CMAKE_CXX_STANDARD 17)\n"
    "set(CMAKE_CXX_STANDARD_REQUIRED ON)\n"
    "find_package(hardware_interface REQUIRED)\n"
    "add_library(probe_obj OBJECT probe.cpp)\n"
    "target_link_libraries(probe_obj PRIVATE hardware_interface::hardware_interface)\n"
  )
  file(WRITE "${probe_dir}/probe.cpp" "${cpp_body}")
  string(REPLACE ";" "\\;" escaped_prefix_path "${CMAKE_PREFIX_PATH}")
  try_compile(${var_name}
    "${probe_dir}/build"
    "${probe_dir}"
    probe_${var_name}
    CMAKE_FLAGS "-DCMAKE_PREFIX_PATH=${escaped_prefix_path}"
  )
endfunction()

grab_hw_check_compile(GRAB_HW_HAS_INTERFACE_PARAMS "
#include <hardware_interface/system_interface.hpp>
#include <hardware_interface/types/hardware_component_interface_params.hpp>
class CheckSys : public hardware_interface::SystemInterface {
public:
  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareComponentInterfaceParams &) override {
    return hardware_interface::CallbackReturn::SUCCESS;
  }
  hardware_interface::return_type read(
    const rclcpp::Time &, const rclcpp::Duration &) override {
    return hardware_interface::return_type::OK;
  }
  hardware_interface::return_type write(
    const rclcpp::Time &, const rclcpp::Duration &) override {
    return hardware_interface::return_type::OK;
  }
};
")

grab_hw_check_compile(GRAB_HW_HAS_MANAGED_INTERFACES "
#include <hardware_interface/system_interface.hpp>
class CheckManaged : public hardware_interface::SystemInterface {
public:
  hardware_interface::return_type read(
    const rclcpp::Time &, const rclcpp::Duration &) override {
    (void)on_export_state_interfaces();
    return hardware_interface::return_type::OK;
  }
  hardware_interface::return_type write(
    const rclcpp::Time &, const rclcpp::Duration &) override {
    return hardware_interface::return_type::OK;
  }
};
")

set(GRAB_HW_COMPILE_DEFS)
if(GRAB_HW_HAS_INTERFACE_PARAMS)
  list(APPEND GRAB_HW_COMPILE_DEFS GRAB_HW_USE_INTERFACE_PARAMS=1)
else()
  list(APPEND GRAB_HW_COMPILE_DEFS GRAB_HW_USE_INTERFACE_PARAMS=0)
endif()
if(GRAB_HW_HAS_MANAGED_INTERFACES)
  list(APPEND GRAB_HW_COMPILE_DEFS GRAB_HW_USE_MANAGED_INTERFACES=1)
else()
  list(APPEND GRAB_HW_COMPILE_DEFS GRAB_HW_USE_MANAGED_INTERFACES=0)
endif()

add_library(${PROJECT_NAME} SHARED
  src/esp32_protocol.cpp
  src/esp32_serial_transport.cpp
  src/grab_system_hardware.cpp
)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_compile_definitions(${PROJECT_NAME} PUBLIC ${GRAB_HW_COMPILE_DEFS})
target_link_libraries(${PROJECT_NAME} PUBLIC
  hardware_interface::hardware_interface
  pluginlib::pluginlib
  rclcpp::rclcpp
  rclcpp_lifecycle::rclcpp_lifecycle
  ${std_msgs_TARGETS}
  ${std_srvs_TARGETS}
)

pluginlib_export_plugin_description_file(hardware_interface grab_hardware_plugins.xml)

install(
  TARGETS ${PROJECT_NAME}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  DIRECTORY include/
  DESTINATION include
)

install(
  FILES grab_hardware_plugins.xml
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_esp32_protocol test/test_esp32_protocol.cpp)
  target_link_libraries(test_esp32_protocol ${PROJECT_NAME})
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(
  hardware_interface
  pluginlib
  rclcpp
  rclcpp_lifecycle
  std_msgs
  std_srvs
)

ament_package()
