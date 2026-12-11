#pragma once
// Actions from a learned policy (vla/baku/baku/franka/deploy.py) over UDP on this PC.
//
// One datagram per policy step, 80 bytes, little-endian:
//   char     magic[4]        "FPA1"
//   uint32   flags           bit 0: enabled (apply the action; 0 = hold still)
//                            bit 1: gripper command: apply action[6] even when not enabled
//                            bit 2: joint target: action[0..6] are the 7 joint positions [rad] to
//                                   go to (safe_rl_symbolic's detours, tools/robot_bridge); the
//                                   Cartesian path and the gripper are left alone
//   uint64   sequence        increments per policy step
//   uint64   home_requests   upper 32 bits: sender session (random per sender start);
//                            lower 32 bits: count, +1 per request for the saved home pose
//   double   action[7]       TeleMoMa action [dx dy dz droll dpitch dyaw gripper]:
//                            base frame, target - current position [m], scipy "xyz"
//                            Euler of R_target R_current^T [rad], gripper 1 = open;
//                            with bit 2: joint positions q1..q7 [rad]
//
// A whole timed joint path to play back (safe_rl_symbolic's HACS detours), in parts of at most
// kMaxPartPoints points, 32 + 56 count bytes each:
//   char     magic[4]        "FPT1"
//   uint32   total           points of the whole path
//   uint64   id              new per path
//   uint32   first           index of this part's first point
//   uint32   count           points in this part
//   double   dt              time between points [s]
//   double   points[count][7] joint positions q1..q7 [rad]
// A playback command for the path with that id, 24 bytes:
//   char     magic[4]        "FPP1"
//   uint32   command         0 pause, 1 resume, 2 abort
//   uint64   id
//   uint64   sequence        increments per command
//
// A reader thread receives; the control loop only calls latest(), latest_path() and
// latest_command(), which never block (try_lock), as quest_input.h does.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace policy_link {

inline constexpr char kMagic[4] = {'F', 'P', 'A', '1'};
inline constexpr size_t kPacketSize = 80;
inline constexpr char kPathMagic[4] = {'F', 'P', 'T', '1'};
inline constexpr char kCommandMagic[4] = {'F', 'P', 'P', '1'};
inline constexpr size_t kPathHeaderSize = 32;
inline constexpr size_t kCommandSize = 24;
inline constexpr uint32_t kMaxPartPoints = 1000;   // 56 kB, within one datagram
inline constexpr uint32_t kMaxPathPoints = 100000;

struct Path {
  uint64_t id{};
  double dt{};
  std::vector<std::array<double, 7>> points;
};

struct Command {
  uint64_t id{};
  uint32_t command{};  // 0 pause, 1 resume, 2 abort
  uint64_t sequence{};  // 0 = none received yet
};

struct Packet {
  uint64_t sequence{};  // 0 = nothing received yet
  uint64_t home_requests{};
  bool enabled{};
  bool gripper{};  // flags bit 1
  bool joint{};    // flags bit 2: action = joint positions
  std::array<double, 7> action{};
  int64_t receive_steady_ns{};
  int64_t receive_ns{};  // system clock, for telemetry
};

inline int64_t steady_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline int64_t system_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

// Parses one datagram; false if it is not a valid packet.
inline bool parse(const unsigned char* data, size_t size, Packet& out) {
  static_assert(sizeof(double) == 8);
  if (size != kPacketSize || std::memcmp(data, kMagic, 4) != 0) {
    return false;
  }
  uint32_t flags = 0;
  std::memcpy(&flags, data + 4, 4);
  std::memcpy(&out.sequence, data + 8, 8);
  std::memcpy(&out.home_requests, data + 16, 8);
  std::memcpy(out.action.data(), data + 24, 56);
  out.enabled = (flags & 1U) != 0;
  out.gripper = (flags & 2U) != 0;
  out.joint = (flags & 4U) != 0;
  for (const double value : out.action) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

class Receiver {
 public:
  Receiver(std::string host, int port) : host_(std::move(host)), port_(port) {}
  ~Receiver() { stop(); }
  Receiver(const Receiver&) = delete;
  Receiver& operator=(const Receiver&) = delete;

  void start() {
    socket_ = ::socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (socket_ < 0) {
      throw std::runtime_error(std::string("policy input: socket: ") + std::strerror(errno));
    }
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(port_));
    if (inet_pton(AF_INET, host_.c_str(), &address.sin_addr) != 1) {
      throw std::runtime_error("policy input: policy_host must be an IPv4 address, got '" + host_ + "'");
    }
    if (::bind(socket_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
      throw std::runtime_error("policy input: cannot listen on " + host_ + ":" + std::to_string(port_) + ": " +
                               std::strerror(errno));
    }
    reader_ = std::jthread([this](const std::stop_token& stop) { read_loop(stop); });
  }

  void stop() {
    reader_.request_stop();
    if (reader_.joinable()) reader_.join();
    if (socket_ >= 0) {
      ::close(socket_);
      socket_ = -1;
    }
  }

  // Non-blocking copy of the newest packet; false if none yet or the writer holds the lock.
  bool latest(Packet& out) const {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || latest_.sequence == 0) {
      return false;
    }
    out = latest_;
    return true;
  }

  // Non-blocking: the newest complete path (null if none yet or the writer holds the lock).
  bool latest_path(std::shared_ptr<const Path>& out) const {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || !path_) {
      return false;
    }
    out = path_;
    return true;
  }

  // Non-blocking: the newest playback command (false if none yet or the writer holds the lock).
  bool latest_command(Command& out) const {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock() || command_.sequence == 0) {
      return false;
    }
    out = command_;
    return true;
  }

  uint64_t rejected() const { return rejected_.load(); }

 private:
  // A path part: kept until its path is complete, then that path is the newest.
  bool take_part(const unsigned char* data, size_t size) {
    uint32_t total = 0, first = 0, count = 0;
    uint64_t id = 0;
    double dt = 0.0;
    std::memcpy(&total, data + 4, 4);
    std::memcpy(&id, data + 8, 8);
    std::memcpy(&first, data + 16, 4);
    std::memcpy(&count, data + 20, 4);
    std::memcpy(&dt, data + 24, 8);
    if (id == 0 || total < 2 || total > kMaxPathPoints || count == 0 || count > kMaxPartPoints || first + count > total ||
        size != kPathHeaderSize + 56 * static_cast<size_t>(count) || !(dt > 0.0) || !std::isfinite(dt)) {
      return false;
    }
    if (!assembling_ || assembling_->id != id || assembling_->points.size() != total || assembling_->dt != dt) {
      assembling_ = std::make_shared<Path>();
      assembling_->id = id;
      assembling_->dt = dt;
      assembling_->points.assign(total, {});
      received_.assign(total, false);
      missing_ = total;
    }
    for (uint32_t k = 0; k < count; ++k) {
      std::array<double, 7>& point = assembling_->points[first + k];
      std::memcpy(point.data(), data + kPathHeaderSize + 56 * static_cast<size_t>(k), 56);
      for (const double value : point) {
        if (!std::isfinite(value)) {
          assembling_.reset();
          return false;
        }
      }
      if (!received_[first + k]) {
        received_[first + k] = true;
        --missing_;
      }
    }
    if (missing_ == 0) {
      std::lock_guard lock(mutex_);
      path_ = std::move(assembling_);
    }
    return true;
  }

  void read_loop(const std::stop_token& stop) {
    std::vector<unsigned char> buffer(65536);
    while (!stop.stop_requested()) {
      pollfd descriptor{socket_, POLLIN, 0};
      if (::poll(&descriptor, 1, 100) <= 0) {
        continue;
      }
      const ssize_t size = ::recv(socket_, buffer.data(), buffer.size(), 0);
      if (size >= 4 && std::memcmp(buffer.data(), kPathMagic, 4) == 0) {
        if (static_cast<size_t>(size) < kPathHeaderSize || !take_part(buffer.data(), static_cast<size_t>(size))) {
          rejected_.fetch_add(1);
        }
        continue;
      }
      if (size == static_cast<ssize_t>(kCommandSize) && std::memcmp(buffer.data(), kCommandMagic, 4) == 0) {
        Command command;
        std::memcpy(&command.command, buffer.data() + 4, 4);
        std::memcpy(&command.id, buffer.data() + 8, 8);
        std::memcpy(&command.sequence, buffer.data() + 16, 8);
        if (command.command > 2 || command.sequence == 0) {
          rejected_.fetch_add(1);
          continue;
        }
        std::lock_guard lock(mutex_);
        command_ = command;
        continue;
      }
      Packet packet;
      if (size <= 0 || !parse(buffer.data(), static_cast<size_t>(size), packet) || packet.sequence == 0) {
        rejected_.fetch_add(1);
        continue;
      }
      packet.receive_steady_ns = steady_ns();
      packet.receive_ns = system_ns();
      std::lock_guard lock(mutex_);
      latest_ = packet;
    }
  }

  std::string host_;
  int port_;
  int socket_{-1};
  mutable std::mutex mutex_;
  Packet latest_;
  std::shared_ptr<const Path> path_;
  Command command_;
  std::shared_ptr<Path> assembling_;  // (the reader thread's own)
  std::vector<bool> received_;
  uint32_t missing_{0};
  std::atomic<uint64_t> rejected_{0};
  std::jthread reader_;
};

}  // namespace policy_link
