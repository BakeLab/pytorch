#pragma once

#include <torch/headeronly/macros/Macros.h>
#include <bit>
#include <cstdint>
#include <type_traits>

HIDDEN_NAMESPACE_BEGIN(torch, headeronly, detail)

// The device intrinsics are not constexpr, so they have to sit behind
// `if !consteval` or a constant expression reaching one is a hard error
// during device compilation rather than merely ill-formed-no-diagnostic.
C10_HOST_DEVICE constexpr float fp32_from_bits(uint32_t w) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if !consteval {
    return __uint_as_float((unsigned int)w);
  }
#endif
  return std::bit_cast<float>(w);
}

C10_HOST_DEVICE constexpr uint32_t fp32_to_bits(float f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if !consteval {
    return (uint32_t)__float_as_uint(f);
  }
#endif
  return std::bit_cast<uint32_t>(f);
}

// std::countl_zero is not callable from device code without
// --expt-relaxed-constexpr, which an out-of-tree extension need not pass.
C10_HOST_DEVICE constexpr uint32_t count_leading_zeros(uint32_t x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  if !consteval {
    return __clz(x);
  }
#endif
  return std::countl_zero(x);
}

// Rounds x to float, setting the last bit if inexact ("round to odd"). float
// has at least two more mantissa bits than the narrower formats and covers
// their ranges, so rounding the result to one of them again rounds x correctly.
C10_HOST_DEVICE inline float round_to_odd_float(double x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  // Truncate, then set the last bit if inexact (false for NaN).
  const float t = __double2float_rz(x);
  return fp32_from_bits(
      fp32_to_bits(t) | ((static_cast<double>(t) != x) & (x == x)));
#else
  const auto f = static_cast<float>(x);
  const auto back = static_cast<double>(f);
  auto bits = fp32_to_bits(f);
  // A round-to-nearest result that is inexact (false for NaN) with an even
  // last bit is stepped one ulp toward x, without branches.
  const uint32_t step = (back != x) & (x == x) & ~bits & 1u;
  // |back| < |x|, as back and x have the same sign and x != 0 when step is 1.
  // Only comparisons and conversions on double: SYCL's FP64 conversion
  // emulation (for GPUs without FP64) rejects negation, fabs and select.
  const uint32_t up = (back < x) == (x > 0);
  bits += step * (2 * up - 1);
  return fp32_from_bits(bits);
#endif
}

HIDDEN_NAMESPACE_END(torch, headeronly, detail)

namespace c10::detail {
using torch::headeronly::detail::count_leading_zeros;
using torch::headeronly::detail::fp32_from_bits;
using torch::headeronly::detail::fp32_to_bits;
using torch::headeronly::detail::round_to_odd_float;
} // namespace c10::detail
