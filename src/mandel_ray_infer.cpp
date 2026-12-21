#include "mandel_ray_infer.h"

#include <mpfr.h>
#include <gmp.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace infer {

// The combinatorial grouping and landing-point routines below are adapted
// from mandel_ray_angles.cpp and mandel_ray_landpoint.cpp so that the viewer
// can infer angles in-process without spawning the command-line tools.

constexpr std::uint64_t kMaxCombinatorialPeriod = 1024;
constexpr std::uint64_t kMaxOrbitSteps = 100000;
constexpr std::size_t kTrajectoryTailPoints = 32;
constexpr std::size_t kNewtonSeeds = 8;
constexpr std::uint64_t kLandingMaxIterations = 100;

std::string trim(std::string_view text) {
    std::size_t begin = 0;
    std::size_t end = text.size();
    while (begin < end &&
           std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) {
        --end;
    }
    return std::string(text.substr(begin, end - begin));
}


class BigInt {
public:
    mpz_t value;

    BigInt() { mpz_init(value); }
    ~BigInt() { mpz_clear(value); }

    BigInt(const BigInt& other) {
        mpz_init(value);
        mpz_set(value, other.value);
    }

    BigInt& operator=(const BigInt& other) {
        if (this != &other) {
            mpz_set(value, other.value);
        }
        return *this;
    }

    BigInt(BigInt&& other) noexcept {
        mpz_init(value);
        mpz_swap(value, other.value);
    }

    BigInt& operator=(BigInt&& other) noexcept {
        if (this != &other) {
            mpz_swap(value, other.value);
        }
        return *this;
    }
};

[[maybe_unused]] bool parse_bigint(std::string_view text, mpz_t out) {
    std::string s = trim(text);
    if (s.empty()) {
        return false;
    }
    std::size_t pos = 0;
    if (s.front() == '+' || s.front() == '-') {
        pos = 1;
    }
    if (pos == s.size()) {
        return false;
    }
    for (std::size_t i = pos; i < s.size(); ++i) {
        if (std::isdigit(static_cast<unsigned char>(s[i])) == 0) {
            return false;
        }
    }
    if (s.front() == '+') {
        s.erase(s.begin());
    }
    return mpz_set_str(out, s.c_str(), 10) == 0;
}

std::string bigint_text(const BigInt& value) {
    if (mpz_sgn(value.value) == 0) {
        return "0";
    }
    const std::size_t length = mpz_sizeinbase(value.value, 10) + 2;
    std::vector<char> buffer(length);
    mpz_get_str(buffer.data(), 10, value.value);
    return std::string(buffer.data());
}

struct Angle {
    BigInt num;
    BigInt den;
};

void normalize_angle(Angle& angle) {
    if (mpz_sgn(angle.den.value) == 0) {
        throw std::runtime_error("angle denominator must not be zero");
    }
    if (mpz_sgn(angle.den.value) < 0) {
        mpz_neg(angle.den.value, angle.den.value);
        mpz_neg(angle.num.value, angle.num.value);
    }
    BigInt remainder;
    mpz_mod(remainder.value, angle.num.value, angle.den.value);
    mpz_set(angle.num.value, remainder.value);
    BigInt divisor;
    mpz_gcd(divisor.value, angle.num.value, angle.den.value);
    if (mpz_cmp_ui(divisor.value, 1) > 0) {
        mpz_divexact(angle.num.value, angle.num.value, divisor.value);
        mpz_divexact(angle.den.value, angle.den.value, divisor.value);
    }
}


class MpReal {
public:
    mpfr_t value;

    explicit MpReal(mpfr_prec_t precision = 64) {
        mpfr_init2(value, precision);
    }

    ~MpReal() { mpfr_clear(value); }

    MpReal(const MpReal& other) {
        mpfr_init2(value, mpfr_get_prec(other.value));
        mpfr_set(value, other.value, MPFR_RNDN);
    }

    MpReal& operator=(const MpReal& other) {
        if (this != &other) {
            const mpfr_prec_t precision = mpfr_get_prec(other.value);
            if (mpfr_get_prec(value) != precision) {
                mpfr_set_prec(value, precision);
            }
            mpfr_set(value, other.value, MPFR_RNDN);
        }
        return *this;
    }

    MpReal(MpReal&& other) noexcept {
        mpfr_init2(value, mpfr_get_prec(other.value));
        mpfr_swap(value, other.value);
    }

    MpReal& operator=(MpReal&& other) noexcept {
        if (this != &other) {
            mpfr_clear(value);
            mpfr_init2(value, mpfr_get_prec(other.value));
            mpfr_swap(value, other.value);
        }
        return *this;
    }
};

class MpComplex {
public:
    MpReal re;
    MpReal im;

    explicit MpComplex(mpfr_prec_t precision)
        : re(precision), im(precision) {}
    MpComplex(const MpComplex&) = default;
    MpComplex& operator=(const MpComplex&) = default;
};

bool mpfr_is_finite(mpfr_srcptr value) {
    return mpfr_nan_p(value) == 0 && mpfr_inf_p(value) == 0;
}

bool complex_is_finite(const MpComplex& value) {
    return mpfr_is_finite(value.re.value) && mpfr_is_finite(value.im.value);
}

bool complex_is_zero(const MpComplex& value) {
    return mpfr_zero_p(value.re.value) != 0 &&
           mpfr_zero_p(value.im.value) != 0;
}

void complex_set(MpComplex& out, const MpComplex& value) {
    out = value;
}

void complex_set_ui(MpComplex& out, unsigned long re, unsigned long im = 0) {
    mpfr_set_ui(out.re.value, re, MPFR_RNDN);
    mpfr_set_ui(out.im.value, im, MPFR_RNDN);
}

void complex_neg(MpComplex& out, const MpComplex& value) {
    MpComplex temp(mpfr_get_prec(out.re.value));
    mpfr_neg(temp.re.value, value.re.value, MPFR_RNDN);
    mpfr_neg(temp.im.value, value.im.value, MPFR_RNDN);
    out = temp;
}

void complex_add(MpComplex& out, const MpComplex& a, const MpComplex& b) {
    MpComplex temp(mpfr_get_prec(out.re.value));
    mpfr_add(temp.re.value, a.re.value, b.re.value, MPFR_RNDN);
    mpfr_add(temp.im.value, a.im.value, b.im.value, MPFR_RNDN);
    out = temp;
}

void complex_sub(MpComplex& out, const MpComplex& a, const MpComplex& b) {
    MpComplex temp(mpfr_get_prec(out.re.value));
    mpfr_sub(temp.re.value, a.re.value, b.re.value, MPFR_RNDN);
    mpfr_sub(temp.im.value, a.im.value, b.im.value, MPFR_RNDN);
    out = temp;
}

void complex_add_ui(MpComplex& out, const MpComplex& a, unsigned long x) {
    MpComplex temp(mpfr_get_prec(out.re.value));
    mpfr_add_ui(temp.re.value, a.re.value, x, MPFR_RNDN);
    mpfr_set(temp.im.value, a.im.value, MPFR_RNDN);
    out = temp;
}

void complex_sub_ui(MpComplex& out, const MpComplex& a, unsigned long x) {
    MpComplex temp(mpfr_get_prec(out.re.value));
    mpfr_sub_ui(temp.re.value, a.re.value, x, MPFR_RNDN);
    mpfr_set(temp.im.value, a.im.value, MPFR_RNDN);
    out = temp;
}

void complex_mul_ui(MpComplex& out, const MpComplex& value, unsigned long n) {
    MpComplex temp(mpfr_get_prec(out.re.value));
    mpfr_mul_ui(temp.re.value, value.re.value, n, MPFR_RNDN);
    mpfr_mul_ui(temp.im.value, value.im.value, n, MPFR_RNDN);
    out = temp;
}

void complex_mul_real(MpComplex& out, const MpReal& scalar,
                      const MpComplex& value) {
    MpComplex temp(mpfr_get_prec(out.re.value));
    mpfr_mul(temp.re.value, scalar.value, value.re.value, MPFR_RNDN);
    mpfr_mul(temp.im.value, scalar.value, value.im.value, MPFR_RNDN);
    out = temp;
}

void complex_mul(MpComplex& out, const MpComplex& a, const MpComplex& b) {
    const mpfr_prec_t precision = mpfr_get_prec(out.re.value);
    MpComplex temp(precision);
    MpReal s1(precision);
    MpReal s2(precision);
    MpReal s3(precision);

    mpfr_mul(s1.value, a.re.value, b.re.value, MPFR_RNDN);
    mpfr_mul(s2.value, a.im.value, b.im.value, MPFR_RNDN);
    mpfr_sub(s1.value, s1.value, s2.value, MPFR_RNDN);

    mpfr_mul(s2.value, a.re.value, b.im.value, MPFR_RNDN);
    mpfr_mul(s3.value, a.im.value, b.re.value, MPFR_RNDN);
    mpfr_add(s2.value, s2.value, s3.value, MPFR_RNDN);

    mpfr_set(temp.re.value, s1.value, MPFR_RNDN);
    mpfr_set(temp.im.value, s2.value, MPFR_RNDN);
    out = temp;
}

void complex_div(MpComplex& out, const MpComplex& a, const MpComplex& b) {
    const mpfr_prec_t precision = mpfr_get_prec(out.re.value);
    MpComplex temp(precision);
    MpReal s1(precision);
    MpReal s2(precision);
    MpReal s3(precision);
    MpReal s4(precision);

    mpfr_mul(s1.value, b.re.value, b.re.value, MPFR_RNDN);
    mpfr_mul(s2.value, b.im.value, b.im.value, MPFR_RNDN);
    mpfr_add(s1.value, s1.value, s2.value, MPFR_RNDN);
    if (mpfr_zero_p(s1.value) != 0) {
        throw std::runtime_error("division by zero in complex arithmetic");
    }

    mpfr_mul(s2.value, a.re.value, b.re.value, MPFR_RNDN);
    mpfr_mul(s3.value, a.im.value, b.im.value, MPFR_RNDN);
    mpfr_add(s2.value, s2.value, s3.value, MPFR_RNDN);
    mpfr_div(s2.value, s2.value, s1.value, MPFR_RNDN);

    mpfr_mul(s3.value, a.im.value, b.re.value, MPFR_RNDN);
    mpfr_mul(s4.value, a.re.value, b.im.value, MPFR_RNDN);
    mpfr_sub(s3.value, s3.value, s4.value, MPFR_RNDN);
    mpfr_div(s3.value, s3.value, s1.value, MPFR_RNDN);

    mpfr_set(temp.re.value, s2.value, MPFR_RNDN);
    mpfr_set(temp.im.value, s3.value, MPFR_RNDN);
    out = temp;
}

void complex_abs(MpReal& out, const MpComplex& value) {
    mpfr_hypot(out.value, value.re.value, value.im.value, MPFR_RNDN);
}

void complex_abs_squared(MpReal& out, const MpComplex& value) {
    MpReal product(mpfr_get_prec(out.value));
    mpfr_sqr(out.value, value.re.value, MPFR_RNDN);
    mpfr_sqr(product.value, value.im.value, MPFR_RNDN);
    mpfr_add(out.value, out.value, product.value, MPFR_RNDN);
}

void complex_sqrt(MpComplex& out, const MpComplex& value) {
    const mpfr_prec_t precision = mpfr_get_prec(out.re.value);
    MpComplex temp(precision);
    MpReal magnitude(precision);
    MpReal a(precision);
    MpReal b(precision);

    mpfr_hypot(magnitude.value, value.re.value, value.im.value, MPFR_RNDN);

    mpfr_add(a.value, magnitude.value, value.re.value, MPFR_RNDN);
    mpfr_div_2ui(a.value, a.value, 1, MPFR_RNDN);
    if (mpfr_sgn(a.value) < 0) {
        mpfr_set_ui(a.value, 0, MPFR_RNDN);
    }
    mpfr_sqrt(a.value, a.value, MPFR_RNDN);

    mpfr_sub(b.value, magnitude.value, value.re.value, MPFR_RNDN);
    mpfr_div_2ui(b.value, b.value, 1, MPFR_RNDN);
    if (mpfr_sgn(b.value) < 0) {
        mpfr_set_ui(b.value, 0, MPFR_RNDN);
    }
    mpfr_sqrt(b.value, b.value, MPFR_RNDN);
    if (mpfr_sgn(value.im.value) < 0) {
        mpfr_neg(b.value, b.value, MPFR_RNDN);
    }

    mpfr_set(temp.re.value, a.value, MPFR_RNDN);
    mpfr_set(temp.im.value, b.value, MPFR_RNDN);
    out = temp;
}

void set_unit_complex(MpComplex& out, const BigInt& numerator,
                      const BigInt& denominator, mpfr_prec_t precision) {
    MpReal pi(precision);
    MpReal angle(precision);
    mpfr_const_pi(pi.value, MPFR_RNDN);
    mpfr_set_z(angle.value, numerator.value, MPFR_RNDN);
    mpfr_mul_ui(angle.value, angle.value, 2, MPFR_RNDN);
    mpfr_mul(angle.value, angle.value, pi.value, MPFR_RNDN);
    mpfr_div_z(angle.value, angle.value, denominator.value, MPFR_RNDN);
    mpfr_sin_cos(out.im.value, out.re.value, angle.value, MPFR_RNDN);
}

void set_unit_complex_ratio(MpComplex& out, uint64_t numerator,
                            uint64_t denominator, mpfr_prec_t precision) {
    BigInt num;
    BigInt den;
    mpz_set_ui(num.value, static_cast<unsigned long>(numerator));
    mpz_set_ui(den.value, static_cast<unsigned long>(denominator));
    set_unit_complex(out, num, den, precision);
}

[[maybe_unused]] bool parse_mpfr_text(std::string_view text, mpfr_t out) {
    const std::string s = trim(text);
    if (s.empty()) {
        return false;
    }
    if (mpfr_set_str(out, s.c_str(), 10, MPFR_RNDN) != 0) {
        return false;
    }
    return mpfr_is_finite(out);
}

std::string format_mpfr(const MpReal& value, int digits) {
    if (mpfr_zero_p(value.value) != 0) {
        return "0";
    }
    std::vector<char> buffer(static_cast<std::size_t>(digits) + 256);
    int written =
        mpfr_snprintf(buffer.data(), buffer.size(), "%.*Rg", digits,
                      value.value);
    if (written < 0) {
        throw std::runtime_error("failed to format MPFR value");
    }
    if (static_cast<std::size_t>(written) >= buffer.size()) {
        buffer.resize(static_cast<std::size_t>(written) + 1);
        written =
            mpfr_snprintf(buffer.data(), buffer.size(), "%.*Rg", digits,
                          value.value);
        if (written < 0) {
            throw std::runtime_error("failed to format MPFR value");
        }
    }
    return std::string(buffer.data(), static_cast<std::size_t>(written));
}


struct AngleInfo {
    bool periodic = false;
    uint64_t preperiod = 0;
    uint64_t period = 1;
};

uint64_t order_of_two(const BigInt& modulus, uint64_t limit) {
    if (mpz_cmp_ui(modulus.value, 1) == 0) {
        return 1;
    }
    BigInt x;
    mpz_set_ui(x.value, 2);
    mpz_mod(x.value, x.value, modulus.value);
    uint64_t order = 1;
    while (mpz_cmp_ui(x.value, 1) != 0) {
        mpz_mul_2exp(x.value, x.value, 1);
        mpz_mod(x.value, x.value, modulus.value);
        ++order;
        if (order > limit) {
            throw std::runtime_error(
                "angle period exceeds the supported limit of " +
                std::to_string(limit));
        }
    }
    return order;
}

AngleInfo compute_angle_info(const Angle& angle) {
    AngleInfo info;
    if (mpz_odd_p(angle.den.value) != 0) {
        info.periodic = true;
        info.preperiod = 0;
        info.period = order_of_two(angle.den, kMaxCombinatorialPeriod);
        return info;
    }

    const mp_bitcnt_t preperiod = mpz_scan1(angle.den.value, 0);
    if (preperiod > kMaxOrbitSteps) {
        throw std::runtime_error(
            "angle preperiod exceeds the supported limit of " +
            std::to_string(kMaxOrbitSteps));
    }
    BigInt odd_part;
    mpz_tdiv_q_2exp(odd_part.value, angle.den.value, preperiod);
    const uint64_t period =
        order_of_two(odd_part, kMaxCombinatorialPeriod);
    if (static_cast<uint64_t>(preperiod) + 1 + period >
        kMaxOrbitSteps) {
        throw std::runtime_error(
            "angle preperiod plus period exceeds the supported limit of " +
            std::to_string(kMaxOrbitSteps));
    }
    info.periodic = false;
    info.preperiod = static_cast<uint64_t>(preperiod);
    info.period = period;
    return info;
}

std::vector<char> kneading_symbols(const Angle& angle, uint64_t period) {
    BigInt numerator_plus_denominator;
    mpz_add(numerator_plus_denominator.value, angle.num.value,
            angle.den.value);
    BigInt x;
    mpz_set(x.value, angle.num.value);
    BigInt twice;
    std::vector<char> symbols;
    symbols.reserve(static_cast<std::size_t>(period));
    for (uint64_t j = 0; j < period; ++j) {
        mpz_mul_2exp(twice.value, x.value, 1);
        const int below = mpz_cmp(twice.value, angle.num.value);
        const int above =
            mpz_cmp(twice.value, numerator_plus_denominator.value);
        if (below == 0 || above == 0) {
            symbols.push_back('*');
        } else if (below > 0 && above < 0) {
            symbols.push_back('1');
        } else {
            symbols.push_back('0');
        }
        mpz_mod(x.value, twice.value, angle.den.value);
    }
    return symbols;
}

void canonicalize_kneading(std::vector<char>& symbols) {
    const uint64_t n = symbols.size();
    for (uint64_t m = 1; m <= n; ++m) {
        if (n % m != 0) {
            continue;
        }
        bool repeats = true;
        for (uint64_t i = m; i < n; ++i) {
            if (symbols[i] != symbols[i % m]) {
                repeats = false;
                break;
            }
        }
        if (repeats) {
            symbols.resize(static_cast<std::size_t>(m));
            return;
        }
    }
}

std::vector<uint64_t> internal_address_from_kneading(
    const std::vector<char>& symbols) {
    const uint64_t n = symbols.size();
    std::vector<uint64_t> address;
    uint64_t current = 1;
    std::vector<char> reference(1, '1');
    while (current <= n) {
        address.push_back(current);
        uint64_t count = 0;
        for (uint64_t i = 0; i < n; ++i) {
            if (symbols[i] == reference[i % reference.size()]) {
                ++count;
            } else {
                break;
            }
        }
        const uint64_t next = count + 1;
        if (next <= current) {
            throw std::runtime_error(
                "internal address computation did not progress");
        }
        reference.resize(static_cast<std::size_t>(next));
        for (uint64_t i = 0; i < next; ++i) {
            reference[i] = symbols[i % n];
        }
        current = next;
    }
    return address;
}

uint64_t rho_value(const std::vector<char>& symbols, uint64_t r) {
    const uint64_t n = symbols.size();
    for (;;) {
        if (r >= 1 && r % n != 0) {
            uint64_t m = 0;
            while (symbols[m % n] == symbols[(r + m) % n]) {
                ++m;
            }
            return 1 + r + m;
        }
        ++r;
    }
}

std::vector<uint64_t> compute_denominators(
    const std::vector<uint64_t>& address,
    const std::vector<char>& symbols) {
    std::vector<uint64_t> denominators;
    for (std::size_t i = 0; i + 1 < address.size(); ++i) {
        const uint64_t s0 = address[i];
        const uint64_t s1 = address[i + 1];
        uint64_t rr = s1 % s0;
        if (rr == 0) {
            rr = s0;
        }
        uint64_t x = rr;
        while (x < s0) {
            x = rho_value(symbols, x);
        }
        const uint64_t extra = (x == s0) ? 1 : 2;
        denominators.push_back((s1 - rr) / s0 + extra);
    }
    return denominators;
}

std::vector<uint64_t> compute_numerators(
    const Angle& angle, const std::vector<uint64_t>& address,
    const std::vector<uint64_t>& denominators) {
    std::vector<uint64_t> numerators;
    BigInt x;
    for (std::size_t index = 0; index < denominators.size(); ++index) {
        const uint64_t s = address[index];
        const uint64_t q = denominators[index];
        mpz_set(x.value, angle.num.value);
        uint64_t count = 0;
        for (uint64_t i = 0; i + 1 < q; ++i) {
            if (mpz_cmp(x.value, angle.num.value) <= 0) {
                ++count;
            }
            for (uint64_t t = 0; t < s; ++t) {
                mpz_mul_2exp(x.value, x.value, 1);
                mpz_mod(x.value, x.value, angle.den.value);
            }
        }
        numerators.push_back(count);
    }
    return numerators;
}

struct PeriodicCombo {
    explicit PeriodicCombo(mpfr_prec_t precision) : zeta(precision) {}
    uint64_t cycle_period = 1;
    MpComplex zeta;
};

PeriodicCombo compute_periodic_combo(const Angle& angle,
                                     const AngleInfo& info,
                                     mpfr_prec_t precision) {
    PeriodicCombo combo(precision);
    if (mpz_sgn(angle.num.value) == 0) {
        combo.cycle_period = 1;
        complex_set_ui(combo.zeta, 1);
        return combo;
    }

    std::vector<char> symbols = kneading_symbols(angle, info.period);
    canonicalize_kneading(symbols);
    std::vector<uint64_t> address =
        internal_address_from_kneading(symbols);
    const uint64_t final_period = address.back();
    if (final_period == 1) {
        combo.cycle_period = 1;
        complex_set_ui(combo.zeta, 1);
        return combo;
    }

    const std::vector<uint64_t> denominators =
        compute_denominators(address, symbols);
    const std::vector<uint64_t> numerators =
        compute_numerators(angle, address, denominators);
    if (denominators.empty() || numerators.empty()) {
        throw std::runtime_error(
            "failed to derive the periodic combinatorics");
    }

    const uint64_t previous = address[address.size() - 2];
    uint64_t numerator = numerators.back();
    uint64_t denominator = denominators.back();
    const uint64_t common = std::gcd(numerator, denominator);
    if (common > 1) {
        numerator /= common;
        denominator /= common;
    }

    const bool satellite =
        denominator != 0 && previous != 0 &&
        final_period % previous == 0 &&
        final_period / previous == denominator;
    if (satellite) {
        combo.cycle_period = previous;
        set_unit_complex_ratio(combo.zeta, numerator, denominator,
                               precision);
    } else {
        combo.cycle_period = final_period;
        complex_set_ui(combo.zeta, 1);
    }
    return combo;
}

bool inverse_iteration(const MpComplex& c, const std::vector<MpComplex>& units,
                       uint64_t period, MpComplex& z) {
    const mpfr_prec_t precision = mpfr_get_prec(c.re.value);
    MpComplex w(precision);
    MpReal abs_c(precision);
    MpReal radius(precision);
    MpReal sixteen(precision);
    complex_abs(abs_c, c);
    mpfr_add_ui(radius.value, abs_c.value, 2, MPFR_RNDN);
    mpfr_mul_ui(radius.value, radius.value, 4, MPFR_RNDN);
    mpfr_set_ui(sixteen.value, 16, MPFR_RNDN);
    if (mpfr_cmp(radius.value, sixteen.value) < 0) {
        mpfr_set(radius.value, sixteen.value, MPFR_RNDN);
    }
    complex_mul_real(w, radius, units[0]);

    const uint64_t iterations =
        std::max<uint64_t>(30, 200 / std::max<uint64_t>(1, period));
    for (uint64_t iteration = 0; iteration < iterations; ++iteration) {
        for (uint64_t index = period; index-- > 0;) {
            MpComplex difference(precision);
            MpComplex root(precision);
            complex_sub(difference, w, c);
            complex_sqrt(root, difference);
            MpReal dot(precision);
            MpReal product(precision);
            mpfr_mul(product.value, root.re.value, units[index].re.value,
                     MPFR_RNDN);
            mpfr_mul(dot.value, root.im.value, units[index].im.value,
                     MPFR_RNDN);
            mpfr_add(dot.value, dot.value, product.value, MPFR_RNDN);
            if (mpfr_sgn(dot.value) < 0) {
                mpfr_neg(root.re.value, root.re.value, MPFR_RNDN);
                mpfr_neg(root.im.value, root.im.value, MPFR_RNDN);
            }
            w = root;
        }
    }
    z = w;
    return complex_is_finite(z);
}

void refine_periodic_point(const MpComplex& c, uint64_t period,
                           const MpReal& tolerance, MpComplex& z) {
    const mpfr_prec_t precision = mpfr_get_prec(c.re.value);
    for (int iteration = 0; iteration < 8; ++iteration) {
        MpComplex u(precision);
        MpComplex v(precision);
        complex_set(u, z);
        complex_set_ui(v, 1);
        for (uint64_t k = 0; k < period; ++k) {
            MpComplex v_next(precision);
            MpComplex u_next(precision);
            MpComplex product(precision);
            complex_mul(product, u, v);
            complex_mul_ui(v_next, product, 2);
            complex_mul(product, u, u);
            complex_add(u_next, product, c);
            u = u_next;
            v = v_next;
        }
        MpComplex f(precision);
        MpComplex derivative(precision);
        complex_sub(f, u, z);
        complex_sub_ui(derivative, v, 1);
        if (complex_is_zero(derivative)) {
            break;
        }
        MpComplex step(precision);
        complex_div(step, f, derivative);
        MpReal step_abs(precision);
        complex_abs(step_abs, step);
        if (mpfr_cmp_ui(step_abs.value, 1) > 0) {
            break;
        }
        complex_sub(z, z, step);
        if (mpfr_cmp(step_abs.value, tolerance.value) <= 0) {
            break;
        }
        if (!complex_is_finite(z)) {
            break;
        }
    }
}

void evaluate_periodic_system(const MpComplex& c, const MpComplex& z,
                              uint64_t cycle_period, const MpComplex& zeta,
                              MpComplex& f, MpComplex& fc, MpComplex& fz,
                              MpComplex& g, MpComplex& gc, MpComplex& gz) {
    const mpfr_prec_t precision = mpfr_get_prec(c.re.value);
    MpComplex u(precision);
    MpComplex du(precision);
    MpComplex v(precision);
    MpComplex dv(precision);
    MpComplex w(precision);
    complex_set(u, z);
    complex_set_ui(du, 0);
    complex_set_ui(v, 1);
    complex_set_ui(dv, 0);
    complex_set_ui(w, 0);

    for (uint64_t k = 0; k < cycle_period; ++k) {
        MpComplex vv(precision);
        MpComplex uw(precision);
        MpComplex sum(precision);
        MpComplex w_next(precision);
        complex_mul(vv, v, v);
        complex_mul(uw, u, w);
        complex_add(sum, vv, uw);
        complex_mul_ui(w_next, sum, 2);

        MpComplex product(precision);
        MpComplex du_next(precision);
        complex_mul(product, u, du);
        complex_mul_ui(du_next, product, 2);
        complex_add_ui(du_next, du_next, 1);

        MpComplex v_next(precision);
        complex_mul(product, u, v);
        complex_mul_ui(v_next, product, 2);

        MpComplex du_times_v(precision);
        MpComplex u_times_dv(precision);
        MpComplex dv_next(precision);
        complex_mul(du_times_v, du, v);
        complex_mul(u_times_dv, u, dv);
        complex_add(sum, du_times_v, u_times_dv);
        complex_mul_ui(dv_next, sum, 2);

        MpComplex u_next(precision);
        complex_mul(product, u, u);
        complex_add(u_next, product, c);

        u = u_next;
        du = du_next;
        v = v_next;
        dv = dv_next;
        w = w_next;
    }

    complex_sub(f, u, z);
    complex_set(fc, du);
    complex_sub_ui(fz, v, 1);
    complex_sub(g, v, zeta);
    complex_set(gc, dv);
    complex_set(gz, w);
}

bool newton_periodic(MpComplex& c, MpComplex& z, uint64_t cycle_period,
                     const MpComplex& zeta, const MpReal& tolerance,
                     uint64_t max_iterations, uint64_t& iterations,
                     MpReal& residual) {
    const mpfr_prec_t precision = mpfr_get_prec(c.re.value);
    iterations = 0;
    for (uint64_t iteration = 0; iteration < max_iterations; ++iteration) {
        MpComplex f(precision);
        MpComplex fc(precision);
        MpComplex fz(precision);
        MpComplex g(precision);
        MpComplex gc(precision);
        MpComplex gz(precision);
        evaluate_periodic_system(c, z, cycle_period, zeta, f, fc, fz, g, gc,
                                 gz);
        if (!complex_is_finite(f) || !complex_is_finite(g) ||
            !complex_is_finite(fc) || !complex_is_finite(fz) ||
            !complex_is_finite(gc) || !complex_is_finite(gz)) {
            return false;
        }

        MpComplex determinant(precision);
        MpComplex term(precision);
        complex_mul(determinant, fc, gz);
        complex_mul(term, fz, gc);
        complex_sub(determinant, determinant, term);
        if (complex_is_zero(determinant)) {
            return false;
        }

        MpComplex dc(precision);
        MpComplex dz(precision);
        MpComplex numerator(precision);
        complex_mul(term, f, gz);
        complex_neg(term, term);
        MpComplex term2(precision);
        complex_mul(term2, fz, g);
        complex_add(numerator, term, term2);
        complex_div(dc, numerator, determinant);

        complex_mul(term, fc, g);
        complex_neg(term, term);
        complex_mul(term2, gc, f);
        complex_add(numerator, term, term2);
        complex_div(dz, numerator, determinant);

        MpReal dc_abs(precision);
        MpReal dz_abs(precision);
        complex_abs(dc_abs, dc);
        complex_abs(dz_abs, dz);
        MpReal direction_step(precision);
        if (mpfr_cmp(dc_abs.value, dz_abs.value) >= 0) {
            mpfr_set(direction_step.value, dc_abs.value, MPFR_RNDN);
        } else {
            mpfr_set(direction_step.value, dz_abs.value, MPFR_RNDN);
        }
        if (mpfr_cmp(direction_step.value, tolerance.value) <= 0) {
            ++iterations;
            break;
        }

        MpReal merit0(precision);
        MpReal merit_component(precision);
        complex_abs_squared(merit0, f);
        complex_abs_squared(merit_component, g);
        mpfr_add(merit0.value, merit0.value, merit_component.value,
                 MPFR_RNDN);
        if (mpfr_zero_p(merit0.value) != 0) {
            ++iterations;
            break;
        }

        MpReal lambda(precision);
        mpfr_set_ui(lambda.value, 1, MPFR_RNDN);
        MpReal accepted_step(precision);
        mpfr_set_ui(accepted_step.value, 0, MPFR_RNDN);
        bool accepted = false;
        MpComplex next_c(precision);
        MpComplex next_z(precision);
        for (int backtrack = 0; backtrack < 60; ++backtrack) {
            MpComplex scaled_dc(precision);
            MpComplex scaled_dz(precision);
            complex_mul_real(scaled_dc, lambda, dc);
            complex_mul_real(scaled_dz, lambda, dz);
            complex_add(next_c, c, scaled_dc);
            complex_add(next_z, z, scaled_dz);

            MpComplex nf(precision);
            MpComplex nfc(precision);
            MpComplex nfz(precision);
            MpComplex ng(precision);
            MpComplex ngc(precision);
            MpComplex ngz(precision);
            evaluate_periodic_system(next_c, next_z, cycle_period, zeta, nf,
                                     nfc, nfz, ng, ngc, ngz);
            MpReal merit1(precision);
            complex_abs_squared(merit1, nf);
            complex_abs_squared(merit_component, ng);
            mpfr_add(merit1.value, merit1.value,
                     merit_component.value, MPFR_RNDN);
            if (mpfr_cmp(merit1.value, merit0.value) < 0) {
                complex_abs(dc_abs, scaled_dc);
                complex_abs(dz_abs, scaled_dz);
                if (mpfr_cmp(dc_abs.value, dz_abs.value) >= 0) {
                    mpfr_set(accepted_step.value, dc_abs.value, MPFR_RNDN);
                } else {
                    mpfr_set(accepted_step.value, dz_abs.value, MPFR_RNDN);
                }
                c = next_c;
                z = next_z;
                accepted = true;
                break;
            }
            mpfr_div_2ui(lambda.value, lambda.value, 1, MPFR_RNDN);
        }
        if (!accepted) {
            return false;
        }
        ++iterations;
        if (mpfr_cmp(accepted_step.value, tolerance.value) <= 0) {
            break;
        }
        if (!complex_is_finite(c) || !complex_is_finite(z)) {
            return false;
        }
        MpReal c_abs(precision);
        complex_abs(c_abs, c);
        if (mpfr_cmp_ui(c_abs.value, 1000000) > 0) {
            return false;
        }
    }

    MpComplex f(precision);
    MpComplex fc(precision);
    MpComplex fz(precision);
    MpComplex g(precision);
    MpComplex gc(precision);
    MpComplex gz(precision);
    evaluate_periodic_system(c, z, cycle_period, zeta, f, fc, fz, g, gc, gz);
    MpReal f_abs(precision);
    MpReal g_abs(precision);
    complex_abs(f_abs, f);
    complex_abs(g_abs, g);
    if (mpfr_cmp(f_abs.value, g_abs.value) >= 0) {
        mpfr_set(residual.value, f_abs.value, MPFR_RNDN);
    } else {
        mpfr_set(residual.value, g_abs.value, MPFR_RNDN);
    }
    return mpfr_is_finite(residual.value);
}

void evaluate_preperiodic(const MpComplex& c, uint64_t preperiod,
                          uint64_t period, MpComplex& value,
                          MpComplex& derivative) {
    const mpfr_prec_t precision = mpfr_get_prec(c.re.value);
    MpComplex z(precision);
    MpComplex dz(precision);
    MpComplex z_at_preperiod(precision);
    MpComplex dz_at_preperiod(precision);
    complex_set_ui(z, 0);
    complex_set_ui(dz, 0);
    complex_set_ui(z_at_preperiod, 0);
    complex_set_ui(dz_at_preperiod, 0);
    const uint64_t total = preperiod + period;

    for (uint64_t k = 0; k < total; ++k) {
        if (k == preperiod) {
            complex_set(z_at_preperiod, z);
            complex_set(dz_at_preperiod, dz);
        }
        MpComplex next_dz(precision);
        MpComplex product(precision);
        MpComplex twice_product(precision);
        complex_mul(product, z, dz);
        complex_mul_ui(twice_product, product, 2);
        complex_add_ui(next_dz, twice_product, 1);

        MpComplex next_z(precision);
        complex_mul(product, z, z);
        complex_add(next_z, product, c);
        z = next_z;
        dz = next_dz;
    }
    complex_sub(value, z, z_at_preperiod);
    complex_sub(derivative, dz, dz_at_preperiod);
}

bool newton_preperiodic(MpComplex& c, uint64_t preperiod, uint64_t period,
                        const MpReal& tolerance, uint64_t max_iterations,
                        uint64_t& iterations, MpReal& residual) {
    const mpfr_prec_t precision = mpfr_get_prec(c.re.value);
    iterations = 0;
    for (uint64_t iteration = 0; iteration < max_iterations; ++iteration) {
        MpComplex value(precision);
        MpComplex derivative(precision);
        evaluate_preperiodic(c, preperiod, period, value, derivative);
        if (!complex_is_finite(value) ||
            !complex_is_finite(derivative)) {
            return false;
        }
        if (complex_is_zero(derivative)) {
            return false;
        }
        MpComplex step(precision);
        complex_div(step, value, derivative);
        MpReal direction_step(precision);
        complex_abs(direction_step, step);
        if (mpfr_cmp(direction_step.value, tolerance.value) <= 0) {
            ++iterations;
            break;
        }

        MpReal merit0(precision);
        complex_abs_squared(merit0, value);
        if (mpfr_zero_p(merit0.value) != 0) {
            ++iterations;
            break;
        }

        MpReal lambda(precision);
        mpfr_set_ui(lambda.value, 1, MPFR_RNDN);
        MpReal accepted_step(precision);
        mpfr_set_ui(accepted_step.value, 0, MPFR_RNDN);
        bool accepted = false;
        MpComplex next_c(precision);
        for (int backtrack = 0; backtrack < 60; ++backtrack) {
            MpComplex scaled_step(precision);
            complex_mul_real(scaled_step, lambda, step);
            complex_sub(next_c, c, scaled_step);
            MpComplex next_value(precision);
            MpComplex next_derivative(precision);
            evaluate_preperiodic(next_c, preperiod, period, next_value,
                                 next_derivative);
            MpReal merit1(precision);
            complex_abs_squared(merit1, next_value);
            if (mpfr_cmp(merit1.value, merit0.value) < 0) {
                complex_abs(accepted_step, scaled_step);
                c = next_c;
                accepted = true;
                break;
            }
            mpfr_div_2ui(lambda.value, lambda.value, 1, MPFR_RNDN);
        }
        if (!accepted) {
            return false;
        }
        ++iterations;
        if (mpfr_cmp(accepted_step.value, tolerance.value) <= 0) {
            break;
        }
        if (!complex_is_finite(c)) {
            return false;
        }
        MpReal c_abs(precision);
        complex_abs(c_abs, c);
        if (mpfr_cmp_ui(c_abs.value, 1000000) > 0) {
            return false;
        }
    }
    MpComplex value(precision);
    MpComplex derivative(precision);
    evaluate_preperiodic(c, preperiod, period, value, derivative);
    complex_abs(residual, value);
    return mpfr_is_finite(residual.value);
}

bool validate_periodic(const MpComplex& c, const MpComplex& z,
                       uint64_t cycle_period, const MpReal& check_tolerance) {
    const mpfr_prec_t precision = mpfr_get_prec(c.re.value);
    MpComplex current(precision);
    complex_set(current, z);
    for (uint64_t k = 1; k <= cycle_period; ++k) {
        MpComplex product(precision);
        MpComplex next(precision);
        complex_mul(product, current, current);
        complex_add(next, product, c);
        current = next;
        MpComplex difference(precision);
        complex_sub(difference, current, z);
        MpReal distance(precision);
        complex_abs(distance, difference);
        if (k < cycle_period) {
            if (mpfr_cmp(distance.value, check_tolerance.value) <= 0) {
                return false;
            }
        } else if (mpfr_cmp(distance.value, check_tolerance.value) > 0) {
            return false;
        }
    }
    return true;
}

bool validate_preperiodic(const MpComplex& c, uint64_t preperiod,
                          uint64_t period, const MpReal& check_tolerance) {
    const mpfr_prec_t precision = mpfr_get_prec(c.re.value);
    std::vector<MpComplex> ring;
    ring.reserve(static_cast<std::size_t>(period));
    for (uint64_t i = 0; i < period; ++i) {
        ring.emplace_back(precision);
        complex_set_ui(ring.back(), 0);
    }
    MpComplex z(precision);
    complex_set_ui(z, 0);
    MpComplex z_at_preperiod(precision);
    complex_set_ui(z_at_preperiod, 0);
    bool have_preperiod_value = false;
    const uint64_t total = preperiod + period;

    for (uint64_t k = 0; k <= total; ++k) {
        if (k == preperiod) {
            complex_set(z_at_preperiod, z);
            have_preperiod_value = true;
        }

        if (k >= period && k - period < preperiod) {
            MpComplex difference(precision);
            complex_sub(difference, z, ring[k % period]);
            MpReal distance(precision);
            complex_abs(distance, difference);
            if (mpfr_cmp(distance.value, check_tolerance.value) <= 0) {
                return false;
            }
        }
        if (have_preperiod_value && k > preperiod && k < total) {
            MpComplex difference(precision);
            complex_sub(difference, z, z_at_preperiod);
            MpReal distance(precision);
            complex_abs(distance, difference);
            if (mpfr_cmp(distance.value, check_tolerance.value) <= 0) {
                return false;
            }
        }
        if (k == total) {
            break;
        }
        if (k >= period) {
            ring[k % period] = z;
        } else {
            ring[k] = z;
        }

        MpComplex product(precision);
        MpComplex next(precision);
        complex_mul(product, z, z);
        complex_add(next, product, c);
        z = next;
    }

    if (!have_preperiod_value) {
        return false;
    }
    MpComplex difference(precision);
    complex_sub(difference, z, z_at_preperiod);
    MpReal distance(precision);
    complex_abs(distance, difference);
    return mpfr_cmp(distance.value, check_tolerance.value) <= 0;
}

struct Candidate {
    explicit Candidate(mpfr_prec_t precision)
        : c(precision), residual(precision), distance(precision) {}
    MpComplex c;
    bool exact = false;
    bool residual_ok = false;
    uint64_t iterations = 0;
    MpReal residual;
    MpReal distance;
};

bool candidate_better(const Candidate& a, const Candidate& b) {
    const int rank_a =
        a.exact && a.residual_ok ? 0
        : a.exact               ? 1
        : a.residual_ok         ? 2
                                : 3;
    const int rank_b =
        b.exact && b.residual_ok ? 0
        : b.exact               ? 1
        : b.residual_ok         ? 2
                                : 3;
    if (rank_a != rank_b) {
        return rank_a < rank_b;
    }
    return mpfr_cmp(a.distance.value, b.distance.value) < 0;
}

void debug_candidates(const std::vector<Candidate>& candidates) {
    if (std::getenv("MANDEL_RAY_LANDPOINT_DEBUG") == nullptr) {
        return;
    }
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const Candidate& candidate = candidates[i];
        std::cerr << "mandel-ray-landpoint: debug candidate " << i
                  << ": exact=" << (candidate.exact ? 1 : 0)
                  << " residual_ok=" << (candidate.residual_ok ? 1 : 0)
                  << " iterations=" << candidate.iterations
                  << " residual="
                  << format_mpfr(candidate.residual, 10)
                  << " distance="
                  << format_mpfr(candidate.distance, 10)
                  << " c=(" << format_mpfr(candidate.c.re, 20) << ","
                  << format_mpfr(candidate.c.im, 20) << ")\n";
    }
}

struct LandingResult {
    explicit LandingResult(mpfr_prec_t precision)
        : c(precision), residual(precision) {}
    MpComplex c;
    bool periodic = false;
    uint64_t angle_preperiod = 0;
    uint64_t angle_period = 1;
    uint64_t cycle_period = 1;
    uint64_t iterations = 0;
    MpReal residual;
};

std::vector<MpComplex> make_newton_seeds(
    const std::deque<MpComplex>& tail, mpfr_prec_t precision) {
    std::vector<MpComplex> seeds;
    if (tail.empty()) {
        return seeds;
    }
    for (auto it = tail.rbegin();
         it != tail.rend() && seeds.size() < kNewtonSeeds; ++it) {
        seeds.push_back(*it);
    }
    if (tail.size() >= 3) {
        const MpComplex& c0 = tail[tail.size() - 3];
        const MpComplex& c1 = tail[tail.size() - 2];
        const MpComplex& c2 = tail[tail.size() - 1];
        MpComplex d1(precision);
        MpComplex d2(precision);
        MpComplex denominator(precision);
        complex_sub(d1, c1, c0);
        complex_sub(d2, c2, c1);
        complex_sub(denominator, d2, d1);
        if (!complex_is_zero(denominator)) {
            MpComplex numerator(precision);
            MpComplex quotient(precision);
            MpComplex extrapolated(precision);
            complex_mul(numerator, d2, d2);
            complex_div(quotient, numerator, denominator);
            complex_sub(extrapolated, c2, quotient);
            if (complex_is_finite(extrapolated)) {
                seeds.push_back(extrapolated);
            }
        }
    }
    return seeds;
}

LandingResult compute_landing(const Angle& angle,
                              const std::deque<MpComplex>& last_points,
                              uint64_t max_iterations,
                              const MpReal& tolerance,
                              const MpReal& check_tolerance,
                              const MpReal& residual_limit) {
    const mpfr_prec_t precision =
        mpfr_get_prec(last_points.back().re.value);
    const AngleInfo info = compute_angle_info(angle);
    const MpComplex& last_point = last_points.back();
    const std::vector<MpComplex> seeds =
        make_newton_seeds(last_points, precision);
    std::vector<Candidate> candidates;

    if (info.periodic) {
        const PeriodicCombo combo =
            compute_periodic_combo(angle, info, precision);
        std::vector<MpComplex> units;
        units.reserve(static_cast<std::size_t>(info.period));
        BigInt phase;
        mpz_set(phase.value, angle.num.value);
        for (uint64_t j = 0; j < info.period; ++j) {
            MpComplex unit(precision);
            set_unit_complex(unit, phase, angle.den, precision);
            units.push_back(unit);
            mpz_mul_2exp(phase.value, phase.value, 1);
            mpz_mod(phase.value, phase.value, angle.den.value);
        }

        for (const MpComplex& seed : seeds) {
            MpComplex c(precision);
            MpComplex z(precision);
            complex_set(c, seed);
            if (!inverse_iteration(c, units, info.period, z)) {
                continue;
            }
            refine_periodic_point(c, info.period, tolerance, z);
            MpComplex zeta(precision);
            complex_set(zeta, combo.zeta);
            uint64_t iterations = 0;
            MpReal residual(precision);
            if (!newton_periodic(c, z, combo.cycle_period, zeta,
                                 tolerance, max_iterations, iterations,
                                 residual)) {
                continue;
            }
            Candidate candidate(precision);
            candidate.c = c;
            candidate.iterations = iterations;
            candidate.residual = residual;
            candidate.exact =
                validate_periodic(c, z, combo.cycle_period,
                                  check_tolerance);
            candidate.residual_ok =
                mpfr_cmp(residual.value, residual_limit.value) <= 0;
            MpComplex difference(precision);
            complex_sub(difference, c, last_point);
            complex_abs(candidate.distance, difference);
            candidates.push_back(candidate);
        }

        if (candidates.empty()) {
            throw std::runtime_error(
                "periodic landing-point Newton iteration failed");
        }
        debug_candidates(candidates);
        std::size_t best = 0;
        for (std::size_t i = 1; i < candidates.size(); ++i) {
            if (candidate_better(candidates[i], candidates[best])) {
                best = i;
            }
        }
        if (!candidates[best].exact || !candidates[best].residual_ok) {
            throw std::runtime_error(
                "could not verify the parabolic landing point");
        }
        LandingResult result(precision);
        result.c = candidates[best].c;
        result.periodic = true;
        result.angle_preperiod = info.preperiod;
        result.angle_period = info.period;
        result.cycle_period = combo.cycle_period;
        result.iterations = candidates[best].iterations;
        result.residual = candidates[best].residual;
        return result;
    }

    const uint64_t critical_preperiod = info.preperiod + 1;
    std::vector<char> symbols =
        kneading_symbols(angle, info.preperiod + info.period);
    if (symbols.size() <= info.preperiod) {
        throw std::runtime_error(
            "failed to derive the preperiodic combinatorics");
    }
    std::vector<char> periodic_symbols(
        symbols.begin() + static_cast<std::ptrdiff_t>(info.preperiod),
        symbols.end());
    canonicalize_kneading(periodic_symbols);
    const uint64_t eventual_period = periodic_symbols.size();
    if (eventual_period == 0) {
        throw std::runtime_error(
            "failed to derive the eventual critical-orbit period");
    }
    for (const MpComplex& seed : seeds) {
        MpComplex c(precision);
        complex_set(c, seed);
        uint64_t iterations = 0;
        MpReal residual(precision);
        if (!newton_preperiodic(c, critical_preperiod, eventual_period,
                                tolerance, max_iterations, iterations,
                                residual)) {
            continue;
        }
        Candidate candidate(precision);
        candidate.c = c;
        candidate.iterations = iterations;
        candidate.residual = residual;
        candidate.exact = validate_preperiodic(
            c, critical_preperiod, eventual_period, check_tolerance);
        candidate.residual_ok =
            mpfr_cmp(residual.value, residual_limit.value) <= 0;
        MpComplex difference(precision);
        complex_sub(difference, c, last_point);
        complex_abs(candidate.distance, difference);
        candidates.push_back(candidate);
    }

    if (candidates.empty()) {
        throw std::runtime_error(
            "preperiodic landing-point Newton iteration failed");
    }
    debug_candidates(candidates);
    std::size_t best = 0;
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        if (candidate_better(candidates[i], candidates[best])) {
            best = i;
        }
    }
    if (!candidates[best].exact || !candidates[best].residual_ok) {
        throw std::runtime_error(
            "could not verify the Misiurewicz landing point");
    }
    LandingResult result(precision);
    result.c = candidates[best].c;
    result.periodic = false;
    result.angle_preperiod = info.preperiod;
    result.angle_period = info.period;
    result.cycle_period = eventual_period;
    result.iterations = candidates[best].iterations;
    result.residual = candidates[best].residual;
    return result;
}

void compute_phase_numerator(const Angle& angle, uint64_t k, BigInt& out) {
    if (mpz_cmp_ui(angle.den.value, 1) == 0) {
        mpz_set_ui(out.value, 0);
        return;
    }

    BigInt base;
    mpz_set_ui(base.value, 2);
    mpz_powm_ui(out.value, base.value, static_cast<unsigned long>(k),
                angle.den.value);
    mpz_mul(out.value, out.value, angle.num.value);
    mpz_mod(out.value, out.value, angle.den.value);
}

// Exact values for the four cardinal directions avoid trigonometric noise


void complex_add_real_ui(MpComplex& value, unsigned long x) {
    mpfr_add_ui(value.re.value, value.re.value, x, MPFR_RNDN);
}


struct QValue {
    MpComplex value;
    MpComplex derivative;

    explicit QValue(mpfr_prec_t precision)
        : value(precision), derivative(precision) {}
};

QValue evaluate_qk_with_derivative(const MpComplex& c, uint64_t k,
                                   mpfr_prec_t precision) {
    QValue result(precision);
    MpComplex temp(precision);

    complex_set(result.value, c);
    complex_set_ui(result.derivative, 1, 0);

    for (uint64_t i = 0; i < k; ++i) {
        // derivative = 2 * derivative * value + 1
        complex_mul(temp, result.derivative, result.value);
        complex_mul_ui(result.derivative, temp, 2);
        complex_add_real_ui(result.derivative, 1);

        // value = value^2 + c
        complex_mul(temp, result.value, result.value);
        complex_add(result.value, temp, c);

        if (!complex_is_finite(result.value) ||
            !complex_is_finite(result.derivative)) {
            throw std::runtime_error(
                "non-finite value in polynomial evaluation iteration");
        }
    }

    return result;
}

struct NewtonResult {
    MpComplex c;
    MpReal residual;
    uint64_t iterations = 0;

    explicit NewtonResult(mpfr_prec_t precision)
        : c(precision), residual(precision) {}
};

NewtonResult solve_basic(const MpComplex& start, const MpComplex& target,
                         uint64_t k, uint64_t max_iterations,
                         const MpReal& tolerance, mpfr_prec_t precision) {
    NewtonResult result(precision);
    MpComplex c(start);
    MpComplex value(precision);
    MpComplex derivative(precision);
    MpComplex delta(precision);
    MpComplex temp(precision);
    MpReal abs_delta(precision);
    MpReal abs_c(precision);
    MpReal bound(precision);

    if (!complex_is_finite(start)) {
        throw std::runtime_error("initial point is not finite");
    }

    for (uint64_t iteration = 1; iteration <= max_iterations; ++iteration) {
        try {
            QValue evaluated =
                evaluate_qk_with_derivative(c, k, precision);
            complex_set(value, evaluated.value);
            complex_set(derivative, evaluated.derivative);
        } catch (const std::exception& e) {
            throw std::runtime_error(
                "non-finite value in Newton iteration: " +
                std::string(e.what()));
        }

        if (complex_is_zero(derivative)) {
            throw std::runtime_error("derivative vanished in Newton iteration");
        }

        complex_sub(temp, value, target);
        complex_div(delta, temp, derivative);
        if (!complex_is_finite(delta)) {
            throw std::runtime_error("non-finite step in Newton iteration");
        }

        complex_abs(abs_delta, delta);
        complex_sub(c, c, delta);
        if (!complex_is_finite(c)) {
            throw std::runtime_error("non-finite value in Newton iteration");
        }

        complex_abs(abs_c, c);
        if (mpfr_cmp_ui(abs_c.value, 1) < 0) {
            mpfr_set_ui(abs_c.value, 1, MPFR_RNDN);
        }
        mpfr_mul(bound.value, abs_c.value, tolerance.value, MPFR_RNDN);

        if (mpfr_cmp(abs_delta.value, bound.value) <= 0) {
            QValue evaluated =
                evaluate_qk_with_derivative(c, k, precision);
            complex_sub(temp, evaluated.value, target);
            complex_abs(result.residual, temp);
            complex_set(result.c, c);
            result.iterations = iteration;
            return result;
        }
    }

    throw std::runtime_error(
        "Newton did not converge within " +
        std::to_string(max_iterations) + " iterations");
}

// Exercise 1: after solving q_c^k(c)=t, solve
// F(c) = C + c/(2C) - t = 0, where C = q_c^k(c),
// using Newton's method.  The Newton map is
// c - (2*C^3 - 2*t*C^2 + c*C) / (2*C^2*D + C - c*D),
// where D = (q_c^k)'(c).
NewtonResult solve_refined(const MpComplex& start, const MpComplex& target,
                           uint64_t k, uint64_t max_iterations,
                           const MpReal& tolerance, mpfr_prec_t precision) {
    NewtonResult result(precision);
    MpComplex c(start);
    MpComplex value(precision);
    MpComplex derivative(precision);
    MpComplex c2(precision);
    MpComplex c3(precision);
    MpComplex t_c2(precision);
    MpComplex c_c(precision);
    MpComplex numerator(precision);
    MpComplex denominator(precision);
    MpComplex c_d(precision);
    MpComplex delta(precision);
    MpComplex temp(precision);
    MpReal abs_delta(precision);
    MpReal abs_c(precision);
    MpReal bound(precision);

    if (!complex_is_finite(start)) {
        throw std::runtime_error("initial point is not finite");
    }

    for (uint64_t iteration = 1; iteration <= max_iterations; ++iteration) {
        QValue evaluated = evaluate_qk_with_derivative(c, k, precision);
        complex_set(value, evaluated.value);
        complex_set(derivative, evaluated.derivative);

        complex_mul(c2, value, value);
        complex_mul(c3, c2, value);
        complex_mul_ui(numerator, c3, 2);
        complex_mul(t_c2, target, c2);
        complex_mul_ui(t_c2, t_c2, 2);
        complex_sub(numerator, numerator, t_c2);
        complex_mul(c_c, c, value);
        complex_add(numerator, numerator, c_c);

        complex_mul(denominator, c2, derivative);
        complex_mul_ui(denominator, denominator, 2);
        complex_add(denominator, denominator, value);
        complex_mul(c_d, c, derivative);
        complex_sub(denominator, denominator, c_d);

        if (!complex_is_finite(numerator) ||
            !complex_is_finite(denominator)) {
            throw std::runtime_error(
                "non-finite value in refinement iteration");
        }
        if (complex_is_zero(denominator)) {
            throw std::runtime_error(
                "denominator vanished in refinement iteration");
        }

        complex_div(delta, numerator, denominator);
        if (!complex_is_finite(delta)) {
            throw std::runtime_error(
                "non-finite step in refinement iteration");
        }

        complex_abs(abs_delta, delta);
        complex_sub(c, c, delta);
        if (!complex_is_finite(c)) {
            throw std::runtime_error(
                "non-finite value in refinement iteration");
        }

        complex_abs(abs_c, c);
        if (mpfr_cmp_ui(abs_c.value, 1) < 0) {
            mpfr_set_ui(abs_c.value, 1, MPFR_RNDN);
        }
        mpfr_mul(bound.value, abs_c.value, tolerance.value, MPFR_RNDN);

        if (mpfr_cmp(abs_delta.value, bound.value) <= 0) {
            QValue final_value =
                evaluate_qk_with_derivative(c, k, precision);
            if (complex_is_zero(final_value.value)) {
                throw std::runtime_error(
                    "polynomial value vanished in refinement residual");
            }

            complex_mul_ui(c2, final_value.value, 2);
            complex_div(temp, c, c2);
            complex_add(temp, final_value.value, temp);
            complex_sub(temp, temp, target);
            complex_abs(result.residual, temp);
            complex_set(result.c, c);
            result.iterations = iteration;
            return result;
        }
    }

    throw std::runtime_error(
        "refinement did not converge within " +
        std::to_string(max_iterations) + " iterations");
}



bool angle_less(const Angle& a, const Angle& b) {
    BigInt left;
    BigInt right;
    mpz_mul(left.value, a.num.value, b.den.value);
    mpz_mul(right.value, b.num.value, a.den.value);
    return mpz_cmp(left.value, right.value) < 0;
}

bool angle_equal(const Angle& a, const Angle& b) {
    return mpz_cmp(a.num.value, b.num.value) == 0 &&
           mpz_cmp(a.den.value, b.den.value) == 0;
}

Angle half(const Angle& angle) {
    Angle result;
    mpz_set(result.num.value, angle.num.value);
    mpz_mul_ui(result.den.value, angle.den.value, 2);
    normalize_angle(result);
    return result;
}

Angle half_plus_half(const Angle& angle) {
    Angle result;
    mpz_add(result.num.value, angle.num.value, angle.den.value);
    mpz_mul_ui(result.den.value, angle.den.value, 2);
    normalize_angle(result);
    return result;
}

Angle double_angle(const Angle& angle) {
    Angle result;
    mpz_mul_ui(result.num.value, angle.num.value, 2);
    mpz_set(result.den.value, angle.den.value);
    normalize_angle(result);
    return result;
}

bool in_open_arc(const Angle& x, const Angle& a, const Angle& b) {
    return angle_less(a, x) && angle_less(x, b);
}

std::uint64_t minimal_period_of_tail(const std::vector<char>& symbols,
                                     std::uint64_t preperiod,
                                     std::uint64_t period) {
    for (std::uint64_t candidate = 1; candidate <= period; ++candidate) {
        if (period % candidate != 0) {
            continue;
        }
        bool repeats = true;
        for (std::uint64_t i = candidate; i < period; ++i) {
            if (symbols[preperiod + i] !=
                symbols[preperiod + (i % candidate)]) {
                repeats = false;
                break;
            }
        }
        if (repeats) {
            return candidate;
        }
    }
    return period;
}

std::vector<Angle> angle_orbit(const Angle& start, std::uint64_t length) {
    std::vector<Angle> orbit;
    orbit.reserve(static_cast<std::size_t>(length));
    Angle current = start;
    for (std::uint64_t i = 0; i < length; ++i) {
        orbit.push_back(current);
        current = double_angle(current);
    }
    return orbit;
}

Angle partner_angle(const Angle& theta) {
    if (mpz_sgn(theta.num.value) == 0) {
        return theta;
    }

    const AngleInfo info = compute_angle_info(theta);
    const std::uint64_t n = info.period;
    const std::vector<Angle> orbit = angle_orbit(theta, n);

    const Angle a = half(theta);
    const Angle b = half_plus_half(theta);

    Angle preimage;
    if (mpz_even_p(a.den.value) != 0) {
        preimage = a;
    } else {
        preimage = b;
    }

    for (std::uint64_t step = 1; step < n; ++step) {
        const Angle& orbit_angle = orbit[n - 1 - step];
        const bool orbit_in_first_arc = in_open_arc(orbit_angle, a, b);
        const Angle first = half(preimage);
        const Angle second = half_plus_half(preimage);
        if (in_open_arc(first, a, b) == orbit_in_first_arc) {
            preimage = first;
        } else {
            preimage = second;
        }
    }

    BigInt power_two;
    mpz_ui_pow_ui(power_two.value, 2, static_cast<unsigned long>(n));
    BigInt denominator;
    mpz_sub_ui(denominator.value, power_two.value, 1);
    BigInt numerator;
    mpz_mul(numerator.value, denominator.value, preimage.num.value);
    BigInt twice_numerator;
    mpz_mul_2exp(twice_numerator.value, numerator.value, 1);
    mpz_add(twice_numerator.value, twice_numerator.value,
            preimage.den.value);
    BigInt twice_denominator;
    mpz_mul_2exp(twice_denominator.value, preimage.den.value, 1);
    BigInt rounded;
    mpz_tdiv_q(rounded.value, twice_numerator.value, twice_denominator.value);

    Angle partner;
    mpz_set(partner.num.value, rounded.value);
    mpz_set(partner.den.value, denominator.value);
    normalize_angle(partner);
    return partner;
}

bool strictly_between(const Angle& x, const Angle& a, const Angle& b) {
    return (angle_less(a, x) && angle_less(x, b)) ||
           (angle_less(b, x) && angle_less(x, a));
}

std::vector<Angle> landing_angles(const Angle& theta) {
    const AngleInfo info = compute_angle_info(theta);
    std::vector<Angle> result;

    if (info.periodic) {
        result.push_back(theta);
        const Angle partner = partner_angle(theta);
        if (!angle_equal(partner, theta)) {
            result.push_back(partner);
        }
        std::sort(result.begin(), result.end(), angle_less);
        return result;
    }

    const std::uint64_t preperiod = info.preperiod;
    const std::uint64_t period = info.period;
    const std::vector<Angle> orbit = angle_orbit(theta, preperiod + period);
    const std::vector<char> symbols =
        kneading_symbols(theta, preperiod + period);
    const std::uint64_t kneading_period =
        minimal_period_of_tail(symbols, preperiod, period);
    const std::uint64_t rays_per_point = period / kneading_period;

    std::vector<Angle> current;

    if (rays_per_point > 1) {
        for (std::uint64_t i = 0; i < period; i += kneading_period) {
            current.push_back(orbit[preperiod + i]);
        }
    } else {
        bool primitive = false;
        std::uint64_t characteristic_index = 0;
        Angle characteristic_partner;
        for (std::uint64_t j = 0; j < period; ++j) {
            const Angle& alpha = orbit[preperiod + j];
            const Angle partner = partner_angle(alpha);
            if (strictly_between(theta, alpha, partner)) {
                primitive = true;
                characteristic_index = j;
                characteristic_partner = partner;
                break;
            }
        }

        if (primitive) {
            Angle companion = characteristic_partner;
            const std::uint64_t shift =
                (period - characteristic_index) % period;
            for (std::uint64_t i = 0; i < shift; ++i) {
                companion = double_angle(companion);
            }
            current.push_back(orbit[preperiod]);
            current.push_back(companion);
        } else {
            current.push_back(orbit[preperiod]);
        }
    }

    const Angle a = half(theta);
    const Angle b = half_plus_half(theta);
    for (std::uint64_t i = preperiod; i-- > 0;) {
        const bool orbit_in_first_arc = in_open_arc(orbit[i], a, b);
        std::vector<Angle> next;
        next.reserve(current.size());
        for (const Angle& alpha : current) {
            const Angle first = half(alpha);
            const Angle second = half_plus_half(alpha);
            if (in_open_arc(first, a, b) == orbit_in_first_arc) {
                next.push_back(first);
            } else {
                next.push_back(second);
            }
        }
        current.swap(next);
    }

    std::sort(current.begin(), current.end(), angle_less);
    current.erase(std::unique(current.begin(), current.end(), angle_equal),
                  current.end());
    return current;
}



} // namespace infer
} // namespace

namespace mandel_infer {

namespace {

bool bottcher_angle(double c_re, double c_im, int max_iterations,
                    double& turns) {
    const std::complex<double> c(c_re, c_im);
    if (!(std::abs(c) > 0.0) || !std::isfinite(c_re) ||
        !std::isfinite(c_im)) {
        return false;
    }
    std::complex<double> z = c;
    double phase = std::arg(c);
    bool escaped = false;
    for (int k = 0; k < max_iterations; ++k) {
        const double magnitude = std::abs(z);
        if (magnitude > 1e8) {
            break;
        }
        if (!(magnitude > 0.0)) {
            return false;
        }
        const std::complex<double> square = z * z;
        const std::complex<double> term = 1.0 + c / square;
        const double weight =
            (k < 1023) ? std::ldexp(1.0, -(k + 1)) : 0.0;
        phase += std::arg(term) * weight;
        z = square + c;
        if (std::abs(z) > 2.0) {
            escaped = true;
        }
    }
    if (!escaped || !std::isfinite(phase)) {
        return false;
    }
    turns = phase / (2.0 * 3.141592653589793238462643383279502884);
    turns -= std::floor(turns);
    if (!(turns >= 0.0) || !(turns < 1.0)) {
        return false;
    }
    return true;
}

// The series used by bottcher_angle() takes the principal argument of every
// factor (1 + c / z_k^2).  That does not follow the branch of the Böttcher
// coordinate that is normalized at infinity: when an orbit shadows a
// repelling cycle (as it does near a Misiurewicz parameter) factors can cross
// the negative real axis and the principal-argument series picks up a
// spurious multiple of 2*pi.  The error is not small compared with the width
// of a zoomed-in visible angle arc, and it can make the arc collapse.
//
// Instead, continue the complex logarithmic derivative
//     d/dc log(phi_c(c)) = lim 2^(-(n-1)) z_n'(c) / z_n(c)
// from the sample point to a far-away point, where the principal-argument
// series is guaranteed to have the correct branch because |c| > 2 keeps every
// factor 1 + c / z_k^2 in the right half-plane.  The logarithmic derivative
// is single-valued, so any path in the exterior of the Mandelbrot set can be
// used; following the gradient of log|phi| keeps the path in the exterior.

struct BottcherState {
    double potential = 0.0;
    std::complex<double> derivative = {0.0, 0.0};
};

bool evaluate_bottcher_state(const std::complex<double>& c, int max_iterations,
                             BottcherState& state) {
    if (!std::isfinite(c.real()) || !std::isfinite(c.imag()) ||
        !(std::abs(c) > 0.0)) {
        return false;
    }

    std::complex<double> z = c;
    std::complex<double> derivative = 1.0 / c; // n = 1: z_1 = c, z_1' = 1
    int n = 1;
    while (n < max_iterations && std::norm(z) <= 1.0e16) {
        const std::complex<double> square = z * z;
        const std::complex<double> denominator = square + c;
        if (denominator == std::complex<double>(0.0, 0.0)) {
            return false;
        }
        // normalized derivative D_n = 2^(-(n-1)) z_n' / z_n
        const double power = std::ldexp(1.0, -n);
        derivative = (square * derivative + power) / denominator;
        z = denominator;
        ++n;
    }
    if (std::norm(z) <= 1.0e16) {
        return false;
    }

    const double scale = std::ldexp(1.0, -(n - 1));
    state.potential = std::log(std::abs(z)) * scale;
    state.derivative = derivative;
    return true;
}

bool point_is_exterior(const std::complex<double>& c, int max_iterations) {
    std::complex<double> z(0.0, 0.0);
    for (int k = 0; k < max_iterations; ++k) {
        z = z * z + c;
        if (std::norm(z) > 4.0) {
            return true;
        }
    }
    return false;
}

constexpr double kPathTargetRadius = 2.2;
constexpr double kPathMaxStep = 0.05;
constexpr double kPathMinStep = 1e-13;
constexpr int kPathSafetySamples = 8;
constexpr int kPathMaxAttempts = 80;
constexpr int kPathMaxSegments = 20000;

// 8-point Gauss-Legendre nodes/weights on [-1, 1], symmetric.
constexpr double kGaussNodes[4] = {
    0.1834346424956498, 0.5255324099163290,
    0.7966664774136267, 0.9602898564975363};
constexpr double kGaussWeights[4] = {
    0.3626837833783620, 0.3137066458778873,
    0.2223810344533745, 0.1012285362903763};

bool integrate_derivative_segment(const std::complex<double>& a,
                                  const std::complex<double>& b,
                                  int max_iterations,
                                  std::complex<double>& integral) {
    const std::complex<double> midpoint = 0.5 * (a + b);
    const std::complex<double> half = 0.5 * (b - a);
    std::complex<double> sum(0.0, 0.0);
    for (int i = 0; i < 4; ++i) {
        for (int sign : {-1, 1}) {
            const std::complex<double> point =
                midpoint + half * (static_cast<double>(sign) * kGaussNodes[i]);
            BottcherState state;
            if (!evaluate_bottcher_state(point, max_iterations, state)) {
                return false;
            }
            sum += kGaussWeights[i] * state.derivative;
        }
    }
    integral = half * sum;
    return true;
}

bool try_robust_bottcher_angle(const std::complex<double>& start,
                               int max_iterations, double step_factor,
                               double& turns) {
    std::vector<std::complex<double>> path;
    path.reserve(256);
    path.push_back(start);
    std::complex<double> current = start;

    while (std::abs(current) < kPathTargetRadius) {
        BottcherState state;
        if (!evaluate_bottcher_state(current, max_iterations, state)) {
            return false;
        }
        const double magnitude = std::abs(state.derivative);
        if (!(magnitude > 0.0) || !(state.potential > 0.0)) {
            return false;
        }
        const std::complex<double> direction =
            std::conj(state.derivative) / magnitude;
        double step = std::min(
            kPathMaxStep,
            std::max(1e-12, step_factor * state.potential / magnitude));
        bool accepted = false;
        for (int attempt = 0; attempt < kPathMaxAttempts; ++attempt) {
            const std::complex<double> next = current + direction * step;
            bool safe = true;
            for (int i = 1; i <= kPathSafetySamples; ++i) {
                const double t =
                    static_cast<double>(i) / kPathSafetySamples;
                const std::complex<double> probe =
                    current + (next - current) * t;
                if (!point_is_exterior(probe, max_iterations)) {
                    safe = false;
                    break;
                }
            }
            if (safe) {
                current = next;
                path.push_back(current);
                accepted = true;
                break;
            }
            step *= 0.5;
            if (step < kPathMinStep) {
                break;
            }
        }
        if (!accepted) {
            return false;
        }
        if (path.size() > static_cast<std::size_t>(kPathMaxSegments)) {
            return false;
        }
    }

    std::complex<double> integral(0.0, 0.0);
    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        std::complex<double> segment;
        if (!integrate_derivative_segment(path[i], path[i + 1],
                                          max_iterations, segment)) {
            return false;
        }
        integral += segment;
    }

    double far_turns = 0.0;
    if (!bottcher_angle(path.back().real(), path.back().imag(),
                        max_iterations, far_turns)) {
        return false;
    }
    const double pi = 3.141592653589793238462643383279502884;
    turns = far_turns - integral.imag() / (2.0 * pi);
    turns -= std::floor(turns);
    return turns >= 0.0 && turns < 1.0;
}

bool robust_bottcher_angle(double c_re, double c_im, int max_iterations,
                           double& turns) {
    const std::complex<double> c(c_re, c_im);
    if (!std::isfinite(c_re) || !std::isfinite(c_im) || !(std::abs(c) > 0.0)) {
        return false;
    }
    if (std::abs(c) >= kPathTargetRadius) {
        return bottcher_angle(c_re, c_im, max_iterations, turns);
    }
    for (double factor : {1.0, 0.5, 0.25}) {
        if (try_robust_bottcher_angle(c, max_iterations, factor, turns)) {
            return true;
        }
    }
    return false;
}

infer::Angle angle_from_uint(std::uint64_t p, std::uint64_t q) {
    infer::Angle angle;
    mpz_set_ui(angle.num.value, static_cast<unsigned long>(p));
    mpz_set_ui(angle.den.value, static_cast<unsigned long>(q));
    infer::normalize_angle(angle);
    return angle;
}

std::string angle_text(const infer::Angle& angle) {
    return infer::bigint_text(angle.num) + "/" + infer::bigint_text(angle.den);
}

double angle_value(const infer::Angle& angle) {
    return mpz_get_d(angle.num.value) / mpz_get_d(angle.den.value);
}

double circular_offset(double value, double start) {
    double offset = value - start;
    offset -= std::floor(offset);
    return offset;
}

// Exact length of the arc from `low` to `high` in the direction of
// increasing angles, assuming the two angles lie in an arc shorter than a
// full turn.
double exact_forward_span(const infer::Angle& low, const infer::Angle& high) {
    infer::BigInt numerator;
    infer::BigInt denominator;
    mpz_mul(numerator.value, high.num.value, low.den.value);
    mpz_mul(denominator.value, low.num.value, high.den.value);
    mpz_sub(numerator.value, numerator.value, denominator.value);
    mpz_mul(denominator.value, high.den.value, low.den.value);
    double difference = mpz_get_d(numerator.value) /
                        mpz_get_d(denominator.value);
    if (difference < 0.0) {
        difference += 1.0;
    }
    return difference;
}

std::vector<std::pair<double, double>> angle_segments(double start,
                                                      double width) {
    std::vector<std::pair<double, double>> segments;
    const double end = start + width;
    if (end <= 1.0) {
        segments.emplace_back(start, std::min(1.0, end));
    } else {
        segments.emplace_back(start, 1.0);
        segments.emplace_back(0.0, end - 1.0);
    }
    return segments;
}

std::vector<std::uint64_t> divisors_of_odd_repunit(std::uint64_t d) {
    std::uint64_t value = (1ULL << d) - 1;
    std::vector<std::pair<std::uint64_t, int>> factors;
    std::uint64_t remaining = value;
    for (std::uint64_t p = 2; p * p <= remaining; ++p) {
        if (remaining % p != 0) {
            continue;
        }
        int exponent = 0;
        while (remaining % p == 0) {
            remaining /= p;
            ++exponent;
        }
        factors.emplace_back(p, exponent);
    }
    if (remaining > 1) {
        factors.emplace_back(remaining, 1);
    }

    std::vector<std::uint64_t> divisors{1};
    for (const auto& factor : factors) {
        const std::size_t base_count = divisors.size();
        std::uint64_t power = 1;
        for (int e = 1; e <= factor.second; ++e) {
            power *= factor.first;
            for (std::size_t i = 0; i < base_count; ++i) {
                divisors.push_back(divisors[i] * power);
            }
        }
    }
    return divisors;
}

// Divisors of 2^d - 1 whose multiplicative order of 2 is exactly d.  Such
// odd denominators give angles whose eventual period is exactly d.
std::vector<std::uint64_t> odd_parts_of_exact_period(std::uint64_t d) {
    std::vector<std::uint64_t> result;
    if (d == 0 || d > 32) {
        return result;
    }
    for (std::uint64_t odd_part : divisors_of_odd_repunit(d)) {
        bool has_smaller_period = false;
        for (std::uint64_t e = 1; e < d; ++e) {
            if (d % e != 0) {
                continue;
            }
            const std::uint64_t repunit = (1ULL << e) - 1;
            if (repunit % odd_part == 0) {
                has_smaller_period = true;
                break;
            }
        }
        if (!has_smaller_period) {
            result.push_back(odd_part);
        }
    }
    return result;
}

// Length of the canonical binary expansion of an angle:
// preperiod bits plus the minimal repeating period, or just the finite prefix
// when the denominator is a power of two.
std::uint64_t binary_expansion_length(const infer::Angle& angle) {
    const infer::AngleInfo info = infer::compute_angle_info(angle);
    const mp_bitcnt_t preperiod = mpz_scan1(angle.den.value, 0);
    infer::BigInt odd_part;
    mpz_tdiv_q_2exp(odd_part.value, angle.den.value, preperiod);
    if (mpz_cmp_ui(odd_part.value, 1) == 0) {
        return std::max<std::uint64_t>(
            1, static_cast<std::uint64_t>(preperiod));
    }
    return static_cast<std::uint64_t>(preperiod) + info.period;
}

struct RayTrace {
    std::vector<infer::MpComplex> points;
    std::vector<RayPoint> display;
};

RayTrace trace_ray(const infer::Angle& angle, const InferOptions& options) {
    const mpfr_prec_t precision =
        static_cast<mpfr_prec_t>(std::max<std::uint64_t>(
            options.precision_bits, 64));
    const std::uint64_t depth = std::max<std::uint64_t>(1, options.ray_depth);
    const std::uint64_t sharpness =
        std::max<std::uint64_t>(1, options.ray_sharpness);
    const std::uint64_t max_iterations =
        std::max<std::uint64_t>(1, options.ray_max_iterations);

    infer::MpReal radius(precision);
    mpfr_set_ui(radius.value, 100, MPFR_RNDN);
    infer::MpReal tolerance(precision);
    const std::uint64_t guard_bits = 16;
    const std::uint64_t shift =
        options.precision_bits > guard_bits ? options.precision_bits - guard_bits
                                            : 1;
    mpfr_set_ui_2exp(tolerance.value, 1,
                     -static_cast<mpfr_exp_t>(shift), MPFR_RNDN);

    std::vector<infer::MpReal> target_magnitudes;
    target_magnitudes.reserve(static_cast<std::size_t>(sharpness));
    for (std::uint64_t j = 1; j <= sharpness; ++j) {
        target_magnitudes.emplace_back(precision);
        infer::MpReal exponent(precision);
        mpfr_set_ui(exponent.value, static_cast<unsigned long>(j), MPFR_RNDN);
        mpfr_div_ui(exponent.value, exponent.value,
                    static_cast<unsigned long>(sharpness), MPFR_RNDN);
        mpfr_ui_sub(exponent.value, 1, exponent.value, MPFR_RNDN);
        mpfr_exp2(exponent.value, exponent.value, MPFR_RNDN);
        mpfr_pow(target_magnitudes.back().value, radius.value,
                 exponent.value, MPFR_RNDN);
        if (!infer::mpfr_is_finite(target_magnitudes.back().value)) {
            throw std::runtime_error("target magnitude is not finite");
        }
    }

    infer::MpComplex c(precision);
    infer::set_unit_complex(c, angle.num, angle.den, precision);
    mpfr_mul(c.re.value, c.re.value, radius.value, MPFR_RNDN);
    mpfr_mul(c.im.value, c.im.value, radius.value, MPFR_RNDN);

    RayTrace trace;
    trace.points.reserve(static_cast<std::size_t>(depth * sharpness));
    trace.display.reserve(static_cast<std::size_t>(depth * sharpness));

    for (std::uint64_t k = 1; k <= depth; ++k) {
        infer::BigInt phase_numerator;
        infer::compute_phase_numerator(angle, k, phase_numerator);
        infer::MpComplex phase(precision);
        infer::set_unit_complex(phase, phase_numerator, angle.den, precision);

        for (std::uint64_t j = 1; j <= sharpness; ++j) {
            const std::uint64_t m = (k - 1) * sharpness + j;
            infer::MpReal r(precision);
            infer::MpReal exponent(precision);
            mpfr_set_ui(exponent.value, static_cast<unsigned long>(m),
                        MPFR_RNDN);
            mpfr_div_ui(exponent.value, exponent.value,
                        static_cast<unsigned long>(sharpness), MPFR_RNDN);
            mpfr_neg(exponent.value, exponent.value, MPFR_RNDN);
            mpfr_exp2(exponent.value, exponent.value, MPFR_RNDN);
            mpfr_pow(r.value, radius.value, exponent.value, MPFR_RNDN);
            if (!infer::mpfr_is_finite(r.value)) {
                throw std::runtime_error("radial parameter is not finite");
            }

            infer::MpComplex target(precision);
            infer::complex_mul_real(target, target_magnitudes[j - 1], phase);
            infer::NewtonResult basic =
                infer::solve_basic(c, target, k, max_iterations, tolerance,
                                   precision);
            infer::NewtonResult refined = basic;
            try {
                refined = infer::solve_refined(basic.c, target, k,
                                               max_iterations, tolerance,
                                               precision);
            } catch (const std::exception&) {
                refined = basic;
            }
            c = refined.c;
            trace.points.push_back(c);
            trace.display.push_back(RayPoint{
                mpfr_get_d(c.re.value, MPFR_RNDN),
                mpfr_get_d(c.im.value, MPFR_RNDN)});
        }
    }
    return trace;
}

struct FoundGroup {
    std::vector<infer::Angle> angles;
    std::vector<std::string> texts;
    double span = 0.0;
};

} // namespace

AngleArc bottcher_arc(double re_min, double re_max, double im_min,
                      double im_max, int max_iterations, int samples) {
    AngleArc arc;
    if (!(re_max > re_min) || !(im_max > im_min) || samples <= 0 ||
        max_iterations <= 0 || !std::isfinite(re_min) ||
        !std::isfinite(re_max) || !std::isfinite(im_min) ||
        !std::isfinite(im_max)) {
        return arc;
    }

    std::vector<double> angles;
    angles.reserve(static_cast<std::size_t>(samples) * 4);
    auto sample_point = [&](double re, double im) {
        double turns = 0.0;
        if (robust_bottcher_angle(re, im, max_iterations, turns)) {
            angles.push_back(turns);
        }
    };
    // Only the border of the visible rectangle is needed: the extrema of the
    // Böttcher angle over the visible exterior are attained on its boundary.
    // Bottom and top edges include both corners; the left and right edges
    // only contribute their interior points, so corners are sampled once.
    for (int i = 0; i <= samples; ++i) {
        const double t = static_cast<double>(i) / samples;
        const double re = re_min + (re_max - re_min) * t;
        sample_point(re, im_min);
        sample_point(re, im_max);
    }
    for (int i = 1; i < samples; ++i) {
        const double t = static_cast<double>(i) / samples;
        const double im = im_min + (im_max - im_min) * t;
        sample_point(re_min, im);
        sample_point(re_max, im);
    }
    arc.samples = static_cast<std::size_t>(samples) * 4;
    arc.escaped = angles.size();
    if (angles.empty()) {
        return arc;
    }

    std::sort(angles.begin(), angles.end());
    double largest_gap = -1.0;
    std::size_t gap_index = 0;
    for (std::size_t i = 0; i < angles.size(); ++i) {
        const double next =
            (i + 1 < angles.size()) ? angles[i + 1] : angles[0] + 1.0;
        const double gap = next - angles[i];
        if (gap > largest_gap) {
            largest_gap = gap;
            gap_index = i;
        }
    }
    arc.start = angles[(gap_index + 1) % angles.size()];
    arc.width = std::min(1.0, std::max(0.0, 1.0 - largest_gap));
    arc.valid = true;
    return arc;
}

InferResult infer(const InferOptions& options) {
    InferResult result;

    const bool shortest_mode = options.shortest_binary;
    const std::uint64_t exact_period =
        shortest_mode ? 0 : options.exact_period;
    if (exact_period > 32) {
        result.message =
            "requested period exceeds the supported limit of 32";
        return result;
    }

    const double re_min = options.re_min;
    const double re_max = options.re_max;
    const double im_min = options.im_min;
    const double im_max = options.im_max;
    const AngleArc arc = bottcher_arc(re_min, re_max, im_min, im_max,
                                      options.scan_iterations,
                                      options.scan_samples);
    result.arc = arc;
    if (!arc.valid) {
        result.message = "no escaped points in the visible area";
        return result;
    }
    if (arc.width > 0.5) {
        result.message =
            "visible Böttcher-angle range is too wide; zoom closer to the "
            "Mandelbrot-set boundary";
        return result;
    }

    // Only a tiny tolerance beyond the sampled arc is allowed.  A wider
    // margin admits rational angle groups whose rays lie completely outside
    // the visible Böttcher-angle range; those are unrelated to the view (their
    // rays only appear to bound it because the border samples jump across a
    // very narrow exterior channel).  Such groups used to outrank the real
    // visible group and report a landing point far outside the view.
    const double margin = std::max(arc.width * 1e-4, 1e-15);
    double search_start = arc.start - margin;
    search_start -= std::floor(search_start);
    const double search_width =
        std::min(1.0, std::max(arc.width + 2.0 * margin, 1e-15));
    const std::vector<std::pair<double, double>> segments =
        angle_segments(search_start, search_width);

    const double raw_limit =
        std::max(1.0, options.denominator_factor) /
        std::max(arc.width, 1e-300);
    std::uint64_t denominator_limit = options.max_denominator;
    if (raw_limit < static_cast<double>(denominator_limit)) {
        denominator_limit = static_cast<std::uint64_t>(
            std::ceil(std::min(raw_limit, 4.0e18)));
    }
    denominator_limit = std::max(denominator_limit, options.min_denominator);
    denominator_limit =
        std::min<std::uint64_t>(denominator_limit, options.max_denominator);
    denominator_limit =
        std::min<std::uint64_t>(denominator_limit, 1ULL << 31);

    const std::uint64_t max_period =
        std::max<std::uint64_t>(1, std::min<std::uint64_t>(options.max_period, 32));

    std::set<std::uint64_t> seen_odd_parts;
    std::map<std::string, FoundGroup> groups;
    bool candidate_limit_hit = false;

    auto record_group = [&](const std::vector<infer::Angle>& group) {
        if (group.empty()) {
            return;
        }
        std::size_t low = 0;
        std::size_t high = 0;
        double low_offset =
            circular_offset(angle_value(group[0]), search_start);
        double high_offset = low_offset;
        for (std::size_t i = 1; i < group.size(); ++i) {
            const double offset =
                circular_offset(angle_value(group[i]), search_start);
            if (offset < low_offset) {
                low_offset = offset;
                low = i;
            }
            if (offset > high_offset) {
                high_offset = offset;
                high = i;
            }
        }
        const double span = exact_forward_span(group[low], group[high]);
        std::string key;
        FoundGroup found;
        for (const infer::Angle& member : group) {
            const std::string text = angle_text(member);
            if (!key.empty()) {
                key.push_back(';');
            }
            key += text;
            found.texts.push_back(text);
            found.angles.push_back(member);
        }
        found.span = span;
        groups.emplace(std::move(key), std::move(found));
    };

    bool have_shortest = false;
    infer::Angle shortest_angle;
    std::uint64_t shortest_length = 0;

    const std::uint64_t period_begin = exact_period > 0 ? exact_period : 1;
    const std::uint64_t period_end =
        exact_period > 0 ? exact_period : max_period;
    for (std::uint64_t d = period_begin;
         d <= period_end && !candidate_limit_hit; ++d) {
        if (shortest_mode && have_shortest && d > shortest_length) {
            break;
        }
        const std::vector<std::uint64_t> odd_parts =
            exact_period > 0 ? odd_parts_of_exact_period(d)
                             : divisors_of_odd_repunit(d);
        for (std::uint64_t odd_part : odd_parts) {
            if (odd_part > denominator_limit) {
                continue;
            }
            if (exact_period == 0 &&
                !seen_odd_parts.insert(odd_part).second) {
                continue;
            }
            for (std::uint64_t q = odd_part, s = 0;; ++s) {
                if (shortest_mode && have_shortest) {
                    const std::uint64_t length =
                        odd_part == 1
                            ? std::max<std::uint64_t>(1, s)
                            : static_cast<std::uint64_t>(s) + d;
                    if (length > shortest_length) {
                        break;
                    }
                }
                for (const auto& segment : segments) {
                    const long double lo =
                        static_cast<long double>(segment.first) * q;
                    const long double hi =
                        static_cast<long double>(segment.second) * q;
                    std::uint64_t p0 = 0;
                    std::uint64_t p1 = 0;
                    if (lo <= 0.0L) {
                        p0 = 0;
                    } else {
                        const long double floored = std::floor(lo);
                        p0 = floored >= 1.0L
                                 ? static_cast<std::uint64_t>(floored) - 1
                                 : 0;
                    }
                    p1 = std::min<std::uint64_t>(
                        q - 1, static_cast<std::uint64_t>(std::ceil(hi)) + 1);
                    for (std::uint64_t p = p0; p <= p1; ++p) {
                        if (std::gcd(p, q) != 1) {
                            continue;
                        }
                        const long double value =
                            static_cast<long double>(p) /
                            static_cast<long double>(q);
                        if (value < static_cast<long double>(segment.first) -
                                        1e-15L ||
                            value > static_cast<long double>(segment.second) +
                                        1e-15L) {
                            continue;
                        }
                        if (result.candidates >= options.max_candidates) {
                            candidate_limit_hit = true;
                            break;
                        }
                        ++result.candidates;
                        const infer::Angle angle = angle_from_uint(p, q);
                        if (shortest_mode) {
                            const std::uint64_t length =
                                binary_expansion_length(angle);
                            if (!have_shortest ||
                                length < shortest_length ||
                                (length == shortest_length &&
                                 infer::angle_less(angle,
                                                   shortest_angle))) {
                                have_shortest = true;
                                shortest_angle = angle;
                                shortest_length = length;
                            }
                            continue;
                        }
                        std::vector<infer::Angle> group;
                        try {
                            group = landing_angles(angle);
                        } catch (const std::exception&) {
                            continue;
                        }
                        if (group.size() < 2) {
                            continue;
                        }
                        bool all_inside = true;
                        for (const infer::Angle& member : group) {
                            const double offset =
                                circular_offset(angle_value(member),
                                                search_start);
                            if (offset > search_width + 1e-13) {
                                all_inside = false;
                                break;
                            }
                        }
                        if (!all_inside) {
                            continue;
                        }
                        record_group(group);
                    }
                    if (candidate_limit_hit) {
                        break;
                    }
                }
                if (candidate_limit_hit || q > denominator_limit / 2) {
                    break;
                }
                q *= 2;
            }
            if (candidate_limit_hit) {
                break;
            }
        }
    }

    if (shortest_mode && have_shortest) {
        try {
            record_group(landing_angles(shortest_angle));
        } catch (const std::exception&) {
        }
    }

    result.groups = groups.size();
    if (groups.empty()) {
        if (candidate_limit_hit) {
            result.message =
                "candidate limit reached before any group was found";
        } else if (shortest_mode) {
            result.message =
                "no rational angle found in the visible Böttcher-angle arc";
        } else {
            result.message =
                "no multi-ray group with all angles inside the visible "
                "Böttcher-angle arc";
        }
        return result;
    }

    std::vector<FoundGroup> sorted;
    sorted.reserve(groups.size());
    for (auto& entry : groups) {
        sorted.push_back(std::move(entry.second));
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const FoundGroup& a, const FoundGroup& b) {
                  return a.span > b.span;
              });

    const mpfr_prec_t precision =
        static_cast<mpfr_prec_t>(std::max<std::uint64_t>(
            options.precision_bits, 64));
    infer::MpReal tolerance(precision);
    const std::uint64_t guard_bits = 16;
    const std::uint64_t shift =
        options.precision_bits > guard_bits ? options.precision_bits - guard_bits
                                            : 1;
    mpfr_set_ui_2exp(tolerance.value, 1,
                     -static_cast<mpfr_exp_t>(shift), MPFR_RNDN);
    const std::uint64_t check_bits =
        std::max<std::uint64_t>(16, options.precision_bits / 2);
    infer::MpReal check_tolerance(precision);
    mpfr_set_ui_2exp(check_tolerance.value, 1,
                     -static_cast<mpfr_exp_t>(check_bits), MPFR_RNDN);
    const std::uint64_t residual_bits =
        std::max<std::uint64_t>(8, options.precision_bits / 4);
    infer::MpReal residual_limit(precision);
    mpfr_set_ui_2exp(residual_limit.value, 1,
                     -static_cast<mpfr_exp_t>(residual_bits), MPFR_RNDN);

    const double view_span_re = std::max(1e-300, re_max - re_min);
    const double view_span_im = std::max(1e-300, im_max - im_min);
    const double inset_re = view_span_re * 1e-6;
    const double inset_im = view_span_im * 1e-6;
    const double digits = 50.0;

    bool have_fallback = false;
    FoundGroup fallback;
    double fallback_re = 0.0;
    double fallback_im = 0.0;
    std::string fallback_re_text;
    std::string fallback_im_text;
    double fallback_distance = 0.0;

    std::size_t tested = 0;
    for (const FoundGroup& group : sorted) {
        if (tested >= options.max_landing_tests) {
            break;
        }
        ++tested;
        try {
            const RayTrace trace = trace_ray(group.angles.front(), options);
            if (trace.points.size() < 3) {
                continue;
            }
            std::deque<infer::MpComplex> tail;
            const std::size_t start_index =
                trace.points.size() > 32 ? trace.points.size() - 32 : 0;
            for (std::size_t i = start_index; i < trace.points.size(); ++i) {
                tail.push_back(trace.points[i]);
            }
            const infer::LandingResult landing = compute_landing(
                group.angles.front(), tail, 100, tolerance, check_tolerance,
                residual_limit);
            const double landing_re = mpfr_get_d(landing.c.re.value, MPFR_RNDN);
            const double landing_im = mpfr_get_d(landing.c.im.value, MPFR_RNDN);
            if (!std::isfinite(landing_re) || !std::isfinite(landing_im)) {
                continue;
            }
            const std::string landing_re_text =
                infer::format_mpfr(landing.c.re, static_cast<int>(digits));
            const std::string landing_im_text =
                infer::format_mpfr(landing.c.im, static_cast<int>(digits));
            const bool inside =
                landing_re >= re_min - inset_re &&
                landing_re <= re_max + inset_re &&
                landing_im >= im_min - inset_im &&
                landing_im <= im_max + inset_im;
            if (!inside) {
                const double dx = landing_re < re_min
                                      ? re_min - landing_re
                                      : (landing_re > re_max
                                             ? landing_re - re_max
                                             : 0.0);
                const double dy = landing_im < im_min
                                      ? im_min - landing_im
                                      : (landing_im > im_max
                                             ? landing_im - im_max
                                             : 0.0);
                const double distance = std::hypot(dx, dy);
                if (!have_fallback || distance < fallback_distance) {
                    have_fallback = true;
                    fallback = group;
                    fallback_re = landing_re;
                    fallback_im = landing_im;
                    fallback_distance = distance;
                    fallback_re_text = landing_re_text;
                    fallback_im_text = landing_im_text;
                }
                continue;
            }

            result.selected.angles = group.texts;
            result.selected.span = group.span;
            result.selected.landing_re = landing_re;
            result.selected.landing_im = landing_im;
            result.selected.landing_re_text = landing_re_text;
            result.selected.landing_im_text = landing_im_text;
            for (std::size_t i = 0; i < group.angles.size(); ++i) {
                try {
                    if (i == 0) {
                        result.selected.rays.push_back(trace.display);
                    } else {
                        result.selected.rays.push_back(
                            trace_ray(group.angles[i], options).display);
                    }
                } catch (const std::exception&) {
                    // Keep the rays that could be traced.
                }
            }
            result.landing_inside_view = true;
            result.ok = true;
            result.message = candidate_limit_hit
                                 ? "inference succeeded but the candidate limit "
                                   "was reached; increase max_candidates for a "
                                   "more complete search"
                                 : "inference succeeded";
            return result;
        } catch (const std::exception&) {
            continue;
        }
    }

    if (have_fallback) {
        result.selected.angles = fallback.texts;
        result.selected.span = fallback.span;
        result.selected.landing_re = fallback_re;
        result.selected.landing_im = fallback_im;
        result.selected.landing_re_text = fallback_re_text;
        result.selected.landing_im_text = fallback_im_text;
        try {
            for (const infer::Angle& angle : fallback.angles) {
                result.selected.rays.push_back(trace_ray(angle, options).display);
            }
        } catch (const std::exception&) {
        }
        result.landing_inside_view = false;
        result.ok = true;
        result.message =
            "inference succeeded, but the best landing point is outside the "
            "visible area";
        return result;
    }

    result.message = "no candidate group produced a landing point";
    return result;
}

} // namespace mandel_infer
