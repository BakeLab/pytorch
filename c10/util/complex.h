#pragma once
#include <c10/util/Half.h>
#include <torch/headeronly/util/complex.h>

// Code that is generic over the real scalar types and c10::complex needs both
// overload sets, and neither namespace has all of them: the real overloads are
// in std, the complex ones are in c10 and at global scope. Naming this
// namespace at the call site gets both, and unlike an unqualified call it is
// not shadowed by a member function of the same name -- Vectorized<T>::abs()
// and Scalar::log() would each find themselves.
//
// Do not reach for :: here. Global lookup finds C's int abs(int) for a float
// argument, which truncates, and pow computes in double before narrowing.
namespace c10::math {
using std::abs;
using ::abs;
using std::arg;
using ::arg;
using std::conj;
using ::conj;
using std::norm;
using ::norm;
using std::real;
using ::real;
using std::imag;
using ::imag;
using std::acos;
using ::acos;
using std::acosh;
using ::acosh;
using std::asin;
using ::asin;
using std::asinh;
using ::asinh;
using std::atan;
using ::atan;
using std::atanh;
using ::atanh;
using std::cos;
using ::cos;
using std::cosh;
using ::cosh;
using std::exp;
using ::exp;
using std::expm1;
using ::expm1;
using std::log;
using ::log;
using std::log10;
using ::log10;
using std::log1p;
using ::log1p;
using std::log2;
using ::log2;
using std::pow;
using ::pow;
using std::sin;
using ::sin;
using std::sinh;
using ::sinh;
using std::sqrt;
using ::sqrt;
using std::tan;
using ::tan;
using std::tanh;
using ::tanh;
using std::erf;
using ::erf;
using std::erfc;
using ::erfc;
using std::lgamma;
using ::lgamma;
} // namespace c10::math
