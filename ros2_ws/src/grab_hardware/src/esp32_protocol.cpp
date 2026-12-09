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

#include "grab_hardware/esp32_protocol.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>

namespace grab_hardware
{

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

bool is_horizontal_ws(char c)
{
  return c == ' ' || c == '\t';
}

bool is_any_ws(char c)
{
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

std::string_view trim_whitespace(std::string_view sv)
{
  while (!sv.empty() && is_any_ws(sv.front())) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && is_any_ws(sv.back())) {
    sv.remove_suffix(1);
  }
  return sv;
}

bool consume_prefix(std::string_view & sv, std::string_view prefix)
{
  if (sv.size() < prefix.size() || sv.substr(0, prefix.size()) != prefix) {
    return false;
  }
  sv.remove_prefix(prefix.size());
  return true;
}

std::size_t skip_horizontal_ws(std::string_view & sv)
{
  std::size_t count = 0;
  while (!sv.empty() && is_horizontal_ws(sv.front())) {
    sv.remove_prefix(1);
    ++count;
  }
  return count;
}

bool parse_int(std::string_view & sv, int & out)
{
  if (sv.empty()) {
    return false;
  }
  const char * begin = sv.data();
  const char * end = sv.data() + sv.size();
  int parsed = 0;
  const auto result = std::from_chars(begin, end, parsed);
  if (result.ec != std::errc{} || result.ptr == begin) {
    return false;
  }
  sv.remove_prefix(static_cast<std::size_t>(result.ptr - begin));
  out = parsed;
  return true;
}

}  // namespace

int rad_per_sec_to_rpm(double rad_per_sec, int max_rpm)
{
  if (!std::isfinite(rad_per_sec)) {
    return 0;
  }
  const int abs_limit = std::max(0, max_rpm);
  const std::int64_t rounded = static_cast<std::int64_t>(
    std::llround((rad_per_sec * 60.0) / kTwoPi));
  const std::int64_t clamped = std::clamp(
    rounded,
    -static_cast<std::int64_t>(abs_limit),
    static_cast<std::int64_t>(abs_limit));
  return static_cast<int>(clamped);
}

double rpm_to_rad_per_sec(int rpm)
{
  return (static_cast<double>(rpm) * kTwoPi) / 60.0;
}

int rad_to_deg_int(double rad)
{
  if (!std::isfinite(rad)) {
    return 0;
  }
  const std::int64_t rounded = static_cast<std::int64_t>(
    std::llround((rad * 180.0) / kPi));
  const std::int64_t clamped = std::clamp(
    rounded,
    static_cast<std::int64_t>(std::numeric_limits<int>::min()),
    static_cast<std::int64_t>(std::numeric_limits<int>::max()));
  return static_cast<int>(clamped);
}

double deg_to_rad(int deg)
{
  return (static_cast<double>(deg) * kPi) / 180.0;
}

int meters_to_mm_int(double m)
{
  if (!std::isfinite(m)) {
    return 0;
  }
  const std::int64_t rounded = static_cast<std::int64_t>(std::llround(m * 1000.0));
  const std::int64_t clamped = std::clamp(
    rounded,
    static_cast<std::int64_t>(std::numeric_limits<int>::min()),
    static_cast<std::int64_t>(std::numeric_limits<int>::max()));
  return static_cast<int>(clamped);
}

double mm_to_meters(int mm)
{
  return static_cast<double>(mm) / 1000.0;
}

std::string format_set_left_rpm(int rpm)
{
  return "SET A " + std::to_string(rpm) + "\n";
}

std::string format_set_right_rpm(int rpm)
{
  return "SET B " + std::to_string(rpm) + "\n";
}

std::string format_stop()
{
  return "STOP\n";
}

std::string format_home()
{
  return "HOME\n";
}

std::string format_set_mast_deg(int deg)
{
  return "SET MAST " + std::to_string(deg) + "\n";
}

std::string format_set_lift_mm(int mm)
{
  return "SET LIFT " + std::to_string(mm) + "\n";
}

std::string format_set_slide_mm(int mm)
{
  return "SET SLIDE " + std::to_string(mm) + "\n";
}

std::string format_set_vacuum(bool enable)
{
  return enable ? "VAC 1\n" : "VAC 0\n";
}

bool parse_encoder_line(std::string_view line, int & left_rpm, int & right_rpm)
{
  std::string_view sv = trim_whitespace(line);
  if (!consume_prefix(sv, "[Encoder]")) {
    return false;
  }
  if (skip_horizontal_ws(sv) == 0) {
    return false;
  }
  if (!consume_prefix(sv, "L:")) {
    return false;
  }
  skip_horizontal_ws(sv);

  int parsed_left = 0;
  if (!parse_int(sv, parsed_left)) {
    return false;
  }
  if (skip_horizontal_ws(sv) == 0 || !consume_prefix(sv, "RPM")) {
    return false;
  }
  if (skip_horizontal_ws(sv) == 0 || !consume_prefix(sv, "R:")) {
    return false;
  }
  skip_horizontal_ws(sv);

  int parsed_right = 0;
  if (!parse_int(sv, parsed_right)) {
    return false;
  }
  if (skip_horizontal_ws(sv) == 0 || !consume_prefix(sv, "RPM")) {
    return false;
  }
  if (!sv.empty()) {
    return false;
  }

  left_rpm = parsed_left;
  right_rpm = parsed_right;
  return true;
}

bool parse_manipulator_line(
  std::string_view line,
  int & mast_deg,
  int & lift_mm,
  int & slide_mm,
  bool & vacuum_on)
{
  std::string_view sv = trim_whitespace(line);
  if (!consume_prefix(sv, "[Manip]")) {
    return false;
  }
  if (skip_horizontal_ws(sv) == 0 || !consume_prefix(sv, "M:")) {
    return false;
  }
  skip_horizontal_ws(sv);
  int parsed_mast = 0;
  if (!parse_int(sv, parsed_mast)) {
    return false;
  }
  if (skip_horizontal_ws(sv) == 0 || !consume_prefix(sv, "L:")) {
    return false;
  }
  skip_horizontal_ws(sv);
  int parsed_lift = 0;
  if (!parse_int(sv, parsed_lift)) {
    return false;
  }
  if (skip_horizontal_ws(sv) == 0 || !consume_prefix(sv, "S:")) {
    return false;
  }
  skip_horizontal_ws(sv);
  int parsed_slide = 0;
  if (!parse_int(sv, parsed_slide)) {
    return false;
  }
  if (skip_horizontal_ws(sv) == 0 || !consume_prefix(sv, "V:")) {
    return false;
  }
  skip_horizontal_ws(sv);
  int parsed_vac = 0;
  if (!parse_int(sv, parsed_vac) || (parsed_vac != 0 && parsed_vac != 1)) {
    return false;
  }
  if (!sv.empty()) {
    return false;
  }

  mast_deg = parsed_mast;
  lift_mm = parsed_lift;
  slide_mm = parsed_slide;
  vacuum_on = (parsed_vac == 1);
  return true;
}

}  // namespace grab_hardware
