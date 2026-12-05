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

#ifndef GRAB_HARDWARE__ESP32_SERIAL_TRANSPORT_HPP_
#define GRAB_HARDWARE__ESP32_SERIAL_TRANSPORT_HPP_

#include <string>
#include <string_view>
#include <vector>

namespace grab_hardware
{

class Esp32SerialTransport
{
public:
  Esp32SerialTransport() = default;
  ~Esp32SerialTransport();

  Esp32SerialTransport(const Esp32SerialTransport &) = delete;
  Esp32SerialTransport & operator=(const Esp32SerialTransport &) = delete;

  bool open_port(
    const std::string & port,
    int baud_rate,
    std::string * error_msg = nullptr);
  void close_port();
  bool is_open() const;

  bool write_all(std::string_view data, std::string * error_msg = nullptr);
  std::vector<std::string> read_lines();

private:
  int fd_{-1};
  std::string rx_buffer_;
};

}  // namespace grab_hardware

#endif  // GRAB_HARDWARE__ESP32_SERIAL_TRANSPORT_HPP_
