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

#ifndef GRAB_HARDWARE__ESP32_PROTOCOL_HPP_
#define GRAB_HARDWARE__ESP32_PROTOCOL_HPP_

#include <string>
#include <string_view>

namespace grab_hardware
{

constexpr int kDefaultMaxWheelRpm = 100;

int rad_per_sec_to_rpm(double rad_per_sec, int max_rpm = kDefaultMaxWheelRpm);
double rpm_to_rad_per_sec(int rpm);
int rad_to_deg_int(double rad);
double deg_to_rad(int deg);
int meters_to_mm_int(double m);
double mm_to_meters(int mm);

std::string format_set_left_rpm(int rpm);
std::string format_set_right_rpm(int rpm);
std::string format_stop();
std::string format_home();
std::string format_set_mast_deg(int deg);
std::string format_set_lift_mm(int mm);
std::string format_set_slide_mm(int mm);
std::string format_set_vacuum(bool enable);

bool parse_encoder_line(std::string_view line, int & left_rpm, int & right_rpm);
bool parse_manipulator_line(
  std::string_view line,
  int & mast_deg,
  int & lift_mm,
  int & slide_mm,
  bool & vacuum_on);

}  // namespace grab_hardware

#endif  // GRAB_HARDWARE__ESP32_PROTOCOL_HPP_
