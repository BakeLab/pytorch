#include <gtest/gtest.h>

#include <torch/headeronly/core/DeviceType.h>

TEST(TestDeviceType, TestDeviceType) {
  using torch::headeronly::DeviceType;
  constexpr DeviceType expected_device_types[] = {
      torch::headeronly::kCPU,
      torch::headeronly::kCUDA,
      DeviceType::MKLDNN,
      DeviceType::OPENGL,
      DeviceType::OPENCL,
      DeviceType::IDEEP,
      torch::headeronly::kHIP,
      DeviceType::FPGA,
      DeviceType::MAIA,
      DeviceType::XLA,
      DeviceType::Vulkan,
      DeviceType::Metal,
      torch::headeronly::kXPU,
      torch::headeronly::kMPS,
      torch::headeronly::kMeta,
      DeviceType::HPU,
      DeviceType::VE,
      DeviceType::Lazy,
      DeviceType::IPU,
      DeviceType::MTIA,
      torch::headeronly::kPrivateUse1,
  };
  for (int8_t i = 0; i <
       static_cast<int8_t>(torch::headeronly::COMPILE_TIME_MAX_DEVICE_TYPES);
       i++) {
    EXPECT_EQ(static_cast<DeviceType>(i), expected_device_types[i]);
  }
}
