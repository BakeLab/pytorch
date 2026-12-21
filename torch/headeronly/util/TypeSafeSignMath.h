#pragma once

#include <torch/headeronly/macros/Macros.h>
#include <cmath>
#include <limits>
#include <type_traits>

namespace c10 {

struct Half;
struct BFloat16;

/// Returns true if x < 0
/// NOTE: Needs T(0), so it will fail on a custom type that has no constexpr
///       constructor from an integer.
template <typename T>
inline constexpr bool is_negative(T x) {
  if constexpr (std::is_unsigned_v<T>) {
    // An unsigned value can never be less than zero.
    return false;
  } else {
    return x < T(0);
  }
}

/// Returns the sign of x as -1, 0, 1
/// NOTE: Needs T(0), so it will fail on a custom type that has no constexpr
///       constructor from an integer.
template <typename T>
inline constexpr int signum(T x) {
  if constexpr (std::is_unsigned_v<T>) {
    return T(0) < x;
  } else {
    return (T(0) < x) - (x < T(0));
  }
}

/// Returns true if a and b are not both negative
template <typename T, typename U>
inline constexpr bool signs_differ(T a, U b) {
  return is_negative(a) != is_negative(b);
}

// Suppress sign compare warning when compiling with GCC
// as later does not account for short-circuit rule before
// raising the warning, see https://godbolt.org/z/Tr3Msnz99
#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif

/// Returns true if x is greater than the greatest value of the type Limit
template <typename Limit, typename T>
inline constexpr bool greater_than_max(T x) {
  constexpr bool can_overflow =
      std::numeric_limits<T>::digits > std::numeric_limits<Limit>::digits;
  return can_overflow && x > std::numeric_limits<Limit>::max();
}

#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

/// Returns true if x is less than the lowest value of type Limit
/// NOTE: Needs T(0), so it will fail on a custom type that has no constexpr
///       constructor from an integer.
template <typename Limit, typename T>
inline constexpr bool less_than_lowest(T x) {
  if constexpr (std::is_unsigned_v<T>) {
    // x is unsigned, so it can never be below the lowest value of any type.
    return false;
  } else if constexpr (std::is_unsigned_v<Limit>) {
    // Limit is unsigned, so its lowest value is zero.
    return x < T(0);
  } else {
    return x < std::numeric_limits<Limit>::lowest();
  }
}

} // namespace c10

HIDDEN_NAMESPACE_BEGIN(torch, headeronly)
using c10::greater_than_max;
using c10::is_negative;
using c10::less_than_lowest;
using c10::signs_differ;
using c10::signum;

/// Returns true if the sign bit of x is set (true for -0.0 and -NaN)
template <typename T>
C10_HOST_DEVICE inline bool _signbit(T x) {
  if constexpr (std::is_integral_v<T>) {
    return c10::is_negative(x);
  } else if constexpr (std::is_floating_point_v<T>) {
#if defined(__CUDACC__) || defined(__HIPCC__)
    return ::signbit(x);
#else
    return std::signbit(x);
#endif
  } else if constexpr (
      std::is_same_v<T, c10::Half> || std::is_same_v<T, c10::BFloat16>) {
    // Read the bit directly: device Half->float conversion canonicalizes NaN
    return (x.x & 0x8000) != 0;
  } else {
    static_assert(!std::is_same_v<T, T>, "_signbit: unsupported type");
  }
}
HIDDEN_NAMESPACE_END(torch, headeronly)

namespace c10 {
using torch::headeronly::_signbit;
} // namespace c10
