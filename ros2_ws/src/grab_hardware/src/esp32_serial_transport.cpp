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

#include "grab_hardware/esp32_serial_transport.hpp"

#include <fcntl.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace grab_hardware
{

namespace
{

constexpr std::size_t kMaxRxBufferBytes = 8192;

bool baud_to_speed(int baud_rate, speed_t & speed)
{
  switch (baud_rate) {
    case 9600:
      speed = B9600;
      return true;
    case 19200:
      speed = B19200;
      return true;
    case 38400:
      speed = B38400;
      return true;
    case 57600:
      speed = B57600;
      return true;
    case 115200:
      speed = B115200;
      return true;
    case 230400:
      speed = B230400;
      return true;
    case 460800:
      speed = B460800;
      return true;
    case 921600:
      speed = B921600;
      return true;
    default:
      return false;
  }
}

void set_error(std::string * error_msg, const std::string & msg)
{
  if (error_msg != nullptr) {
    *error_msg = msg;
  }
}

}  // namespace

Esp32SerialTransport::~Esp32SerialTransport()
{
  close_port();
}

bool Esp32SerialTransport::open_port(
  const std::string & port,
  int baud_rate,
  std::string * error_msg)
{
  close_port();

  speed_t speed = B115200;
  if (!baud_to_speed(baud_rate, speed)) {
    set_error(error_msg, "Unsupported serial baud rate: " + std::to_string(baud_rate));
    return false;
  }

  const int fd = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
  if (fd < 0) {
    set_error(
      error_msg,
      "Failed to open serial port '" + port + "': " + std::strerror(errno));
    return false;
  }

  struct termios tty {};
  if (::tcgetattr(fd, &tty) != 0) {
    set_error(error_msg, std::string("tcgetattr failed: ") + std::strerror(errno));
    ::close(fd);
    return false;
  }

  ::cfmakeraw(&tty);
  ::cfsetispeed(&tty, speed);
  ::cfsetospeed(&tty, speed);

  tty.c_cflag |= (CLOCAL | CREAD);
  tty.c_cflag &= ~static_cast<tcflag_t>(CSIZE | PARENB | CSTOPB | CRTSCTS);
  tty.c_cflag |= CS8;
  tty.c_cc[VMIN] = 0;
  tty.c_cc[VTIME] = 0;

  ::tcflush(fd, TCIOFLUSH);
  if (::tcsetattr(fd, TCSANOW, &tty) != 0) {
    set_error(error_msg, std::string("tcsetattr failed: ") + std::strerror(errno));
    ::close(fd);
    return false;
  }

  fd_ = fd;
  rx_buffer_.clear();
  return true;
}

void Esp32SerialTransport::close_port()
{
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  rx_buffer_.clear();
}

bool Esp32SerialTransport::is_open() const
{
  return fd_ >= 0;
}

bool Esp32SerialTransport::write_all(std::string_view data, std::string * error_msg)
{
  if (fd_ < 0) {
    set_error(error_msg, "Serial port is not open");
    return false;
  }

  std::size_t written = 0;
  while (written < data.size()) {
    const ssize_t n = ::write(fd_, data.data() + written, data.size() - written);
    if (n > 0) {
      written += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      struct pollfd pfd {fd_, POLLOUT, 0};
      const int ready = ::poll(&pfd, 1, 20);
      if (ready > 0) {
        continue;
      }
      set_error(error_msg, "Serial write timed out");
      return false;
    }
    set_error(error_msg, std::string("Serial write failed: ") + std::strerror(errno));
    return false;
  }
  return true;
}

std::vector<std::string> Esp32SerialTransport::read_lines()
{
  std::vector<std::string> lines;
  if (fd_ < 0) {
    return lines;
  }

  std::array<char, 256> buf{};
  while (true) {
    const ssize_t n = ::read(fd_, buf.data(), buf.size());
    if (n > 0) {
      rx_buffer_.append(buf.data(), static_cast<std::size_t>(n));
      if (rx_buffer_.size() > kMaxRxBufferBytes) {
        rx_buffer_.erase(0, rx_buffer_.size() - kMaxRxBufferBytes);
      }
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    break;
  }

  std::size_t start = 0;
  while (true) {
    const std::size_t nl = rx_buffer_.find('\n', start);
    if (nl == std::string::npos) {
      break;
    }
    std::string line = rx_buffer_.substr(start, nl - start);
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    lines.push_back(std::move(line));
    start = nl + 1;
  }
  if (start > 0) {
    rx_buffer_.erase(0, start);
  }

  return lines;
}

}  // namespace grab_hardware
