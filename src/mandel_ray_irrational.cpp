#include <mpfr.h>
#include <gmp.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kMaxPoints = 10000000;
constexpr uint64_t kMinPrecision = 32;
constexpr uint64_t kMaxPrecision = 1000000;
constexpr uint64_t kPhaseGuardBits = 64;

std::string trim(std::string_view s) {
    size_t begin = 0;
    size_t end = s.size();
    while (begin < end &&
           std::isspace(static_cast<unsigned char>(s[begin])) != 0) {
        ++begin;
    }
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(s[end - 1])) != 0) {
        --end;
    }
    return std::string(s.substr(begin, end - begin));
}

std::optional<uint64_t> parse_unsigned(std::string_view text) {
    std::string s = trim(text);
    if (s.empty()) {
        return std::nullopt;
    }
    if (s.front() == '+') {
        s.erase(s.begin());
        if (s.empty()) {
            return std::nullopt;
        }
    }

    uint64_t value = 0;
    const char* first = s.data();
    const char* last = s.data() + s.size();
    const auto result = std::from_chars(first, last, value, 10);
    if (result.ec != std::errc{} || result.ptr != last) {
        return std::nullopt;
    }
    return value;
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

bool parse_bigint(std::string_view text, mpz_t out) {
    std::string s = trim(text);
    if (s.empty()) {
        return false;
    }

    size_t pos = 0;
    if (s.front() == '+' || s.front() == '-') {
        pos = 1;
    }
    if (pos == s.size()) {
        return false;
    }
    for (size_t i = pos; i < s.size(); ++i) {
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
    const size_t length = mpz_sizeinbase(value.value, 10) + 2;
    std::vector<char> buffer(length);
    mpz_get_str(buffer.data(), 10, value.value);
    return std::string(buffer.data());
}

class BigRat {
public:
    mpq_t value;

    BigRat() { mpq_init(value); }
    ~BigRat() { mpq_clear(value); }

    BigRat(const BigRat& other) {
        mpq_init(value);
        mpq_set(value, other.value);
    }

    BigRat& operator=(const BigRat& other) {
        if (this != &other) {
            mpq_set(value, other.value);
        }
        return *this;
    }

    BigRat(BigRat&& other) noexcept {
        mpq_init(value);
        mpq_swap(value, other.value);
    }

    BigRat& operator=(BigRat&& other) noexcept {
        if (this != &other) {
            mpq_swap(value, other.value);
        }
        return *this;
    }
};

BigRat rat_from_int(const BigInt& value) {
    BigRat r;
    mpq_set_z(r.value, value.value);
    return r;
}

BigRat rat_from_long(long value) {
    BigRat r;
    mpq_set_si(r.value, value, 1);
    return r;
}

BigRat rat_zero() {
    BigRat r;
    mpq_set_ui(r.value, 0, 1);
    return r;
}


BigRat rat_sub(const BigRat& a, const BigRat& b) {
    BigRat r;
    mpq_sub(r.value, a.value, b.value);
    return r;
}

BigRat rat_mid(const BigRat& a, const BigRat& b) {
    BigRat r;
    mpq_add(r.value, a.value, b.value);
    mpq_div_2exp(r.value, r.value, 1);
    return r;
}

int rat_sign(const BigRat& value) {
    return mpq_sgn(value.value);
}

BigRat rat_scale_pow2(const BigRat& value, uint64_t bits) {
    BigRat r;
    mpq_mul_2exp(r.value, value.value, static_cast<mp_bitcnt_t>(bits));
    return r;
}

BigInt rat_floor(const BigRat& value) {
    BigInt r;
    mpz_fdiv_q(r.value, mpq_numref(value.value), mpq_denref(value.value));
    return r;
}

BigRat rat_sub_int(const BigRat& value, const BigInt& integer) {
    BigRat r;
    BigRat t = rat_from_int(integer);
    mpq_sub(r.value, value.value, t.value);
    return r;
}

using IntPoly = std::vector<BigInt>;  // descending: a_n, ..., a_0
using RatPoly = std::vector<BigRat>;  // descending, empty means zero

void trim_int_poly(IntPoly& p) {
    size_t first = 0;
    while (first < p.size() && mpz_sgn(p[first].value) == 0) {
        ++first;
    }
    if (first > 0) {
        p.erase(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(first));
    }
}

void trim_rat_poly(RatPoly& p) {
    size_t first = 0;
    while (first < p.size() && mpq_sgn(p[first].value) == 0) {
        ++first;
    }
    if (first > 0) {
        p.erase(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(first));
    }
}

RatPoly rat_poly_from_int(const IntPoly& p) {
    RatPoly r;
    r.reserve(p.size());
    for (const BigInt& c : p) {
        r.push_back(rat_from_int(c));
    }
    return r;
}

RatPoly rat_poly_derivative(const RatPoly& p) {
    RatPoly d;
    if (p.size() <= 1) {
        return d;
    }
    const size_t n = p.size() - 1;
    d.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        BigRat c;
        BigRat factor;
        mpq_set_ui(factor.value, static_cast<unsigned long>(n - i), 1);
        mpq_mul(c.value, p[i].value, factor.value);
        d.push_back(std::move(c));
    }
    trim_rat_poly(d);
    return d;
}

RatPoly rat_poly_rem(RatPoly a, const RatPoly& b) {
    if (b.empty()) {
        throw std::runtime_error("internal error: polynomial division by zero");
    }
    BigRat factor;
    BigRat temp;
    while (!a.empty() && a.size() >= b.size()) {
        mpq_div(factor.value, a.front().value, b.front().value);
        for (size_t j = 0; j < b.size(); ++j) {
            mpq_mul(temp.value, factor.value, b[j].value);
            mpq_sub(a[j].value, a[j].value, temp.value);
        }
        trim_rat_poly(a);
    }
    return a;
}

RatPoly rat_poly_div_exact(const RatPoly& a, const RatPoly& b) {
    if (b.empty()) {
        throw std::runtime_error("internal error: polynomial division by zero");
    }
    if (a.empty() || a.size() < b.size()) {
        return {};
    }

    const size_t original_degree = a.size() - 1;
    RatPoly r = a;
    RatPoly q(a.size() - b.size() + 1);
    BigRat factor;
    BigRat temp;
    while (!r.empty() && r.size() >= b.size()) {
        mpq_div(factor.value, r.front().value, b.front().value);
        const size_t current_degree = r.size() - 1;
        const size_t q_index = original_degree - current_degree;
        mpq_add(q[q_index].value, q[q_index].value, factor.value);
        for (size_t j = 0; j < b.size(); ++j) {
            mpq_mul(temp.value, factor.value, b[j].value);
            mpq_sub(r[j].value, r[j].value, temp.value);
        }
        trim_rat_poly(r);
    }
    if (!r.empty()) {
        throw std::runtime_error(
            "internal error: polynomial division was not exact");
    }
    trim_rat_poly(q);
    return q;
}

RatPoly rat_poly_gcd(RatPoly a, RatPoly b) {
    trim_rat_poly(a);
    trim_rat_poly(b);
    while (!b.empty()) {
        RatPoly r = rat_poly_rem(a, b);
        a = std::move(b);
        b = std::move(r);
    }
    if (!a.empty()) {
        BigRat lead = a.front();
        for (BigRat& c : a) {
            mpq_div(c.value, c.value, lead.value);
        }
        trim_rat_poly(a);
    }
    return a;
}

IntPoly int_poly_from_rat_primitive(const RatPoly& p) {
    if (p.empty()) {
        return {};
    }

    BigInt lcm;
    mpz_set_ui(lcm.value, 1);
    for (const BigRat& c : p) {
        mpz_lcm(lcm.value, lcm.value, mpq_denref(c.value));
    }

    IntPoly result;
    result.reserve(p.size());
    for (const BigRat& c : p) {
        BigInt scaled;
        BigInt numerator;
        mpz_set(numerator.value, mpq_numref(c.value));
        mpz_mul(scaled.value, numerator.value, lcm.value);
        mpz_divexact(scaled.value, scaled.value, mpq_denref(c.value));
        result.push_back(std::move(scaled));
    }

    BigInt common;
    mpz_set_ui(common.value, 0);
    for (const BigInt& c : result) {
        mpz_gcd(common.value, common.value, c.value);
    }
    for (BigInt& c : result) {
        mpz_divexact(c.value, c.value, common.value);
    }
    if (mpz_sgn(result.front().value) < 0) {
        for (BigInt& c : result) {
            mpz_neg(c.value, c.value);
        }
    }
    trim_int_poly(result);
    return result;
}

IntPoly squarefree_primitive_poly(const IntPoly& p) {
    RatPoly rp = rat_poly_from_int(p);
    RatPoly derivative = rat_poly_derivative(rp);
    RatPoly g = rat_poly_gcd(rp, derivative);
    RatPoly squarefree = rat_poly_div_exact(rp, g);
    return int_poly_from_rat_primitive(squarefree);
}

BigRat eval_int_poly(const IntPoly& p, const BigRat& x) {
    BigRat acc = rat_zero();
    BigRat coeff;
    for (const BigInt& c : p) {
        mpq_mul(acc.value, acc.value, x.value);
        mpq_set_z(coeff.value, c.value);
        mpq_add(acc.value, acc.value, coeff.value);
    }
    return acc;
}

BigInt eval_int_poly_at_int(const IntPoly& p, const BigInt& x) {
    BigInt acc;
    mpz_set_ui(acc.value, 0);
    BigInt coeff;
    for (const BigInt& c : p) {
        mpz_mul(acc.value, acc.value, x.value);
        mpz_add(acc.value, acc.value, c.value);
    }
    return acc;
}

bool int_poly_is_zero_at(const IntPoly& p, const BigInt& x) {
    BigInt value = eval_int_poly_at_int(p, x);
    return mpz_sgn(value.value) == 0;
}

BigRat eval_rat_poly(const RatPoly& p, const BigRat& x) {
    BigRat acc = rat_zero();
    for (const BigRat& c : p) {
        mpq_mul(acc.value, acc.value, x.value);
        mpq_add(acc.value, acc.value, c.value);
    }
    return acc;
}

void normalize_sturm_poly(RatPoly& p) {
    if (p.empty()) {
        return;
    }
    BigRat abs_lead;
    mpq_abs(abs_lead.value, p.front().value);
    for (BigRat& c : p) {
        mpq_div(c.value, c.value, abs_lead.value);
    }
}

std::vector<RatPoly> build_sturm_sequence(const IntPoly& integer_poly) {
    std::vector<RatPoly> sturm;
    RatPoly p = rat_poly_from_int(integer_poly);
    if (p.empty()) {
        return sturm;
    }
    sturm.push_back(p);
    sturm.push_back(rat_poly_derivative(p));
    while (!sturm.back().empty()) {
        RatPoly remainder =
            rat_poly_rem(sturm[sturm.size() - 2], sturm.back());
        if (remainder.empty()) {
            break;
        }
        for (BigRat& c : remainder) {
            mpq_neg(c.value, c.value);
        }
        normalize_sturm_poly(remainder);
        sturm.push_back(std::move(remainder));
    }
    return sturm;
}

int sign_variations(const std::vector<RatPoly>& sturm, const BigRat& x) {
    int previous = 0;
    int variations = 0;
    for (const RatPoly& p : sturm) {
        if (p.empty()) {
            continue;
        }
        const int sign = rat_sign(eval_rat_poly(p, x));
        if (sign == 0) {
            continue;
        }
        if (previous != 0 && sign != previous) {
            ++variations;
        }
        previous = sign;
    }
    return variations;
}

uint64_t real_root_count(const std::vector<RatPoly>& sturm,
                         const BigRat& lo, const BigRat& hi) {
    const int a = sign_variations(sturm, lo);
    const int b = sign_variations(sturm, hi);
    if (a < b) {
        throw std::runtime_error("internal error: inconsistent Sturm count");
    }
    return static_cast<uint64_t>(a - b);
}

// Pick an interior dyadic rational that is not a root.  This lets the
// recursive Sturm bisection keep non-root endpoints.
BigRat choose_nonroot_split(const IntPoly& poly, const BigRat& lo,
                            const BigRat& hi) {
    BigRat width = rat_sub(hi, lo);
    const unsigned max_bits = std::numeric_limits<unsigned long>::digits;
    for (unsigned t = 1; t < max_bits; ++t) {
        const unsigned long count = 1UL << t;
        for (unsigned long k = 1; k < count; ++k) {
            BigRat fraction;
            mpq_set_ui(fraction.value, k, count);
            BigRat candidate;
            mpq_mul(candidate.value, width.value, fraction.value);
            mpq_add(candidate.value, candidate.value, lo.value);
            if (mpq_sgn(eval_int_poly(poly, candidate).value) != 0) {
                return candidate;
            }
        }
    }
    throw std::runtime_error(
        "internal error: could not find a non-root split point");
}

struct RootInterval {
    BigRat lo;
    BigRat hi;
    bool exact = false;
};

// Select the index-th root (zero based) of poly in the open interval (lo, hi).
// lo and hi must not be roots, and poly must be squarefree.
RootInterval select_root_between(const IntPoly& poly,
                                 const std::vector<RatPoly>& sturm,
                                 BigRat lo, BigRat hi, uint64_t index) {
    uint64_t count = real_root_count(sturm, lo, hi);
    if (index >= count) {
        throw std::runtime_error("internal error: root index out of range");
    }
    while (count > 1) {
        BigRat mid = choose_nonroot_split(poly, lo, hi);
        const uint64_t left = real_root_count(sturm, lo, mid);
        if (index < left) {
            hi = std::move(mid);
            count = left;
        } else {
            index -= left;
            lo = std::move(mid);
            count -= left;
        }
    }
    RootInterval result;
    result.lo = std::move(lo);
    result.hi = std::move(hi);
    return result;
}

// Refine [lo,hi] until its width is at most 2^-bits or an exact rational
// root is found.  The polynomial signs at the two endpoints must differ.
void refine_root(const IntPoly& poly, BigRat& lo, BigRat& hi, bool& exact,
                 uint64_t bits) {
    if (exact) {
        return;
    }
    const int sign_lo = rat_sign(eval_int_poly(poly, lo));
    if (sign_lo == 0) {
        hi = lo;
        exact = true;
        return;
    }

    BigRat eps;
    mpq_set_ui(eps.value, 1, 1);
    mpq_div_2exp(eps.value, eps.value, static_cast<mp_bitcnt_t>(bits));

    for (;;) {
        BigRat width = rat_sub(hi, lo);
        if (mpq_cmp(width.value, eps.value) <= 0) {
            return;
        }
        BigRat mid = rat_mid(lo, hi);
        BigRat value = eval_int_poly(poly, mid);
        const int sign_mid = rat_sign(value);
        if (sign_mid == 0) {
            lo = mid;
            hi = std::move(mid);
            exact = true;
            return;
        }
        if (sign_mid == sign_lo) {
            lo = std::move(mid);
        } else {
            hi = std::move(mid);
        }
    }
}

BigRat cauchy_bound(const IntPoly& p) {
    if (p.size() <= 1) {
        return rat_from_long(1);
    }
    BigInt max_abs;
    mpz_set_ui(max_abs.value, 0);
    for (size_t i = 1; i < p.size(); ++i) {
        BigInt abs_value;
        mpz_abs(abs_value.value, p[i].value);
        if (mpz_cmp(abs_value.value, max_abs.value) > 0) {
            mpz_set(max_abs.value, abs_value.value);
        }
    }
    BigInt lead_abs;
    mpz_abs(lead_abs.value, p.front().value);
    BigRat ratio = rat_from_int(max_abs);
    BigRat lead_rat = rat_from_int(lead_abs);
    mpq_div(ratio.value, ratio.value, lead_rat.value);
    BigRat one = rat_from_long(1);
    mpq_add(ratio.value, ratio.value, one.value);
    return ratio;
}

class MpReal {
public:
    mpfr_t value;

    explicit MpReal(mpfr_prec_t precision) { mpfr_init2(value, precision); }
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
};

class MpComplex {
public:
    MpReal re;
    MpReal im;

    explicit MpComplex(mpfr_prec_t precision) : re(precision), im(precision) {}
    MpComplex(const MpComplex&) = default;
    MpComplex& operator=(const MpComplex&) = default;
};

struct Workspace {
    MpReal s1;
    MpReal s2;
    MpReal s3;
    MpReal s4;

    explicit Workspace(mpfr_prec_t precision)
        : s1(precision), s2(precision), s3(precision), s4(precision) {}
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

void complex_set_ui(MpComplex& value, unsigned long re, unsigned long im) {
    mpfr_set_ui(value.re.value, re, MPFR_RNDN);
    mpfr_set_ui(value.im.value, im, MPFR_RNDN);
}

void complex_set(MpComplex& out, const MpComplex& value) {
    mpfr_set(out.re.value, value.re.value, MPFR_RNDN);
    mpfr_set(out.im.value, value.im.value, MPFR_RNDN);
}

void complex_add(MpComplex& out, const MpComplex& a, const MpComplex& b) {
    mpfr_add(out.re.value, a.re.value, b.re.value, MPFR_RNDN);
    mpfr_add(out.im.value, a.im.value, b.im.value, MPFR_RNDN);
}

void complex_sub(MpComplex& out, const MpComplex& a, const MpComplex& b) {
    mpfr_sub(out.re.value, a.re.value, b.re.value, MPFR_RNDN);
    mpfr_sub(out.im.value, a.im.value, b.im.value, MPFR_RNDN);
}

void complex_add_real_ui(MpComplex& value, unsigned long x) {
    mpfr_add_ui(value.re.value, value.re.value, x, MPFR_RNDN);
}

void complex_mul_ui(MpComplex& out, const MpComplex& value, unsigned long n) {
    mpfr_mul_ui(out.re.value, value.re.value, n, MPFR_RNDN);
    mpfr_mul_ui(out.im.value, value.im.value, n, MPFR_RNDN);
}

void complex_mul_real(MpComplex& out, const MpReal& scalar,
                      const MpComplex& value) {
    mpfr_mul(out.re.value, scalar.value, value.re.value, MPFR_RNDN);
    mpfr_mul(out.im.value, scalar.value, value.im.value, MPFR_RNDN);
}

void complex_mul(MpComplex& out, const MpComplex& a, const MpComplex& b,
                 Workspace& w) {
    mpfr_mul(w.s1.value, a.re.value, b.re.value, MPFR_RNDN);
    mpfr_mul(w.s2.value, a.im.value, b.im.value, MPFR_RNDN);
    mpfr_sub(w.s1.value, w.s1.value, w.s2.value, MPFR_RNDN);

    mpfr_mul(w.s2.value, a.re.value, b.im.value, MPFR_RNDN);
    mpfr_mul(w.s3.value, a.im.value, b.re.value, MPFR_RNDN);
    mpfr_add(w.s2.value, w.s2.value, w.s3.value, MPFR_RNDN);

    mpfr_set(out.re.value, w.s1.value, MPFR_RNDN);
    mpfr_set(out.im.value, w.s2.value, MPFR_RNDN);
}

void complex_div(MpComplex& out, const MpComplex& a, const MpComplex& b,
                 Workspace& w) {
    mpfr_mul(w.s1.value, b.re.value, b.re.value, MPFR_RNDN);
    mpfr_mul(w.s2.value, b.im.value, b.im.value, MPFR_RNDN);
    mpfr_add(w.s1.value, w.s1.value, w.s2.value, MPFR_RNDN);
    if (mpfr_zero_p(w.s1.value) != 0) {
        throw std::runtime_error("division by zero in complex arithmetic");
    }

    mpfr_mul(w.s2.value, a.re.value, b.re.value, MPFR_RNDN);
    mpfr_mul(w.s3.value, a.im.value, b.im.value, MPFR_RNDN);
    mpfr_add(w.s2.value, w.s2.value, w.s3.value, MPFR_RNDN);
    mpfr_div(w.s2.value, w.s2.value, w.s1.value, MPFR_RNDN);

    mpfr_mul(w.s3.value, a.im.value, b.re.value, MPFR_RNDN);
    mpfr_mul(w.s4.value, a.re.value, b.im.value, MPFR_RNDN);
    mpfr_sub(w.s3.value, w.s3.value, w.s4.value, MPFR_RNDN);
    mpfr_div(w.s3.value, w.s3.value, w.s1.value, MPFR_RNDN);

    mpfr_set(out.re.value, w.s2.value, MPFR_RNDN);
    mpfr_set(out.im.value, w.s3.value, MPFR_RNDN);
}

void complex_abs(MpReal& out, const MpComplex& value) {
    mpfr_hypot(out.value, value.re.value, value.im.value, MPFR_RNDN);
}

void complex_set_z(MpComplex& value, mpz_srcptr z) {
    mpfr_set_z(value.re.value, z, MPFR_RNDN);
    mpfr_set_ui(value.im.value, 0, MPFR_RNDN);
}

void complex_add_real_z(MpComplex& value, mpz_srcptr z) {
    mpfr_add_z(value.re.value, value.re.value, z, MPFR_RNDN);
}

// Evaluate P(z) and P'(z) by Horner's rule for a real-coefficient polynomial
// stored from the highest degree to the constant term.
void evaluate_poly_and_derivative(const IntPoly& polynomial,
                                  const MpComplex& z,
                                  mpfr_prec_t precision, Workspace& w,
                                  MpComplex& value, MpComplex& derivative) {
    if (polynomial.empty()) {
        complex_set_ui(value, 0, 0);
        complex_set_ui(derivative, 0, 0);
        return;
    }

    complex_set_z(value, polynomial.front().value);
    complex_set_ui(derivative, 0, 0);
    MpComplex temp(precision);
    for (size_t i = 1; i < polynomial.size(); ++i) {
        complex_mul(temp, derivative, z, w);
        complex_add(derivative, temp, value);
        complex_mul(temp, value, z, w);
        complex_set(value, temp);
        complex_add_real_z(value, polynomial[i].value);
    }
}

struct PolynomialNewtonResult {
    MpComplex root;
    uint64_t iterations = 0;

    explicit PolynomialNewtonResult(mpfr_prec_t precision) : root(precision) {}
};

PolynomialNewtonResult solve_polynomial_root_newton(
    const IntPoly& polynomial, const MpComplex& start,
    uint64_t max_iterations, mpfr_prec_t precision) {
    if (polynomial.size() <= 1) {
        throw std::runtime_error(
            "internal error: cannot Newton-solve a constant polynomial");
    }
    if (!complex_is_finite(start)) {
        throw std::runtime_error("polynomial initial value is not finite");
    }

    PolynomialNewtonResult result(precision);
    MpComplex z(start);
    MpComplex value(precision);
    MpComplex derivative(precision);
    MpComplex delta(precision);
    MpReal abs_delta(precision);
    MpReal abs_z(precision);
    MpReal bound(precision);
    MpReal tolerance(precision);
    Workspace w(precision);

    if (precision <= 16) {
        throw std::runtime_error("internal error: precision too small for root Newton");
    }
    mpfr_set_ui_2exp(tolerance.value, 1,
                     -static_cast<mpfr_exp_t>(precision - 16), MPFR_RNDN);

    for (uint64_t iteration = 1; iteration <= max_iterations; ++iteration) {
        evaluate_poly_and_derivative(polynomial, z, precision, w, value,
                                     derivative);
        if (!complex_is_finite(value) || !complex_is_finite(derivative)) {
            throw std::runtime_error(
                "non-finite value in polynomial Newton iteration");
        }
        if (complex_is_zero(derivative)) {
            throw std::runtime_error(
                "derivative vanished in polynomial Newton iteration");
        }

        complex_div(delta, value, derivative, w);
        if (!complex_is_finite(delta)) {
            throw std::runtime_error(
                "non-finite step in polynomial Newton iteration");
        }

        complex_abs(abs_delta, delta);
        complex_sub(z, z, delta);
        if (!complex_is_finite(z)) {
            throw std::runtime_error(
                "non-finite value in polynomial Newton iteration");
        }

        complex_abs(abs_z, z);
        if (mpfr_cmp_ui(abs_z.value, 1) < 0) {
            mpfr_set_ui(abs_z.value, 1, MPFR_RNDN);
        }
        mpfr_mul(bound.value, abs_z.value, tolerance.value, MPFR_RNDN);

        if (mpfr_cmp(abs_delta.value, bound.value) <= 0) {
            complex_set(result.root, z);
            result.iterations = iteration;
            return result;
        }
    }

    throw std::runtime_error(
        "polynomial Newton did not converge within " +
        std::to_string(max_iterations) + " iterations");
}

bool rat_equals_ratio(const BigRat& value, unsigned long numerator,
                      unsigned long denominator) {
    BigRat other;
    mpq_set_ui(other.value, numerator, denominator);
    return mpq_equal(value.value, other.value) != 0;
}

// Set a unit complex number exp(2*pi*i*phase) where phase is an exact rational
// in [0,1).  The fractional phase for an irrational angle is kept as an exact
// rational derived from the polynomial root bracket, so no trigonometric
// phase error accumulates with k.
void set_unit_complex_from_phase(MpComplex& out, const BigRat& phase,
                                 mpfr_prec_t precision) {
    if (rat_equals_ratio(phase, 0, 1) || rat_equals_ratio(phase, 1, 1)) {
        complex_set_ui(out, 1, 0);
        return;
    }
    if (rat_equals_ratio(phase, 1, 2)) {
        mpfr_set_si(out.re.value, -1, MPFR_RNDN);
        mpfr_set_ui(out.im.value, 0, MPFR_RNDN);
        return;
    }
    if (rat_equals_ratio(phase, 1, 4)) {
        mpfr_set_ui(out.re.value, 0, MPFR_RNDN);
        mpfr_set_ui(out.im.value, 1, MPFR_RNDN);
        return;
    }
    if (rat_equals_ratio(phase, 3, 4)) {
        mpfr_set_ui(out.re.value, 0, MPFR_RNDN);
        mpfr_set_si(out.im.value, -1, MPFR_RNDN);
        return;
    }

    const mpfr_prec_t work_precision = precision + 32;
    MpReal ratio(work_precision);
    MpReal angle(work_precision);
    MpReal pi(work_precision);
    MpReal sine(work_precision);
    MpReal cosine(work_precision);
    mpfr_set_q(ratio.value, phase.value, MPFR_RNDN);
    mpfr_const_pi(pi.value, MPFR_RNDN);
    mpfr_mul_ui(pi.value, pi.value, 2, MPFR_RNDN);
    mpfr_mul(angle.value, ratio.value, pi.value, MPFR_RNDN);
    mpfr_sin_cos(sine.value, cosine.value, angle.value, MPFR_RNDN);
    mpfr_set(out.re.value, cosine.value, MPFR_RNDN);
    mpfr_set(out.im.value, sine.value, MPFR_RNDN);
}

struct QValue {
    MpComplex value;
    MpComplex derivative;

    explicit QValue(mpfr_prec_t precision)
        : value(precision), derivative(precision) {}
};

QValue evaluate_qk_with_derivative(const MpComplex& c, uint64_t k,
                                   mpfr_prec_t precision, Workspace& w) {
    QValue result(precision);
    MpComplex temp(precision);

    complex_set(result.value, c);
    complex_set_ui(result.derivative, 1, 0);

    for (uint64_t i = 0; i < k; ++i) {
        // derivative = 2 * derivative * value + 1
        complex_mul(temp, result.derivative, result.value, w);
        complex_mul_ui(result.derivative, temp, 2);
        complex_add_real_ui(result.derivative, 1);

        // value = value^2 + c
        complex_mul(temp, result.value, result.value, w);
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
    Workspace w(precision);

    if (!complex_is_finite(start)) {
        throw std::runtime_error("initial point is not finite");
    }

    for (uint64_t iteration = 1; iteration <= max_iterations; ++iteration) {
        try {
            QValue evaluated =
                evaluate_qk_with_derivative(c, k, precision, w);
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
        complex_div(delta, temp, derivative, w);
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
                evaluate_qk_with_derivative(c, k, precision, w);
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
// F(c) = C + c/(2C) - t = 0, where C = q_c^k(c).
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
    Workspace w(precision);

    if (!complex_is_finite(start)) {
        throw std::runtime_error("initial point is not finite");
    }

    for (uint64_t iteration = 1; iteration <= max_iterations; ++iteration) {
        QValue evaluated = evaluate_qk_with_derivative(c, k, precision, w);
        complex_set(value, evaluated.value);
        complex_set(derivative, evaluated.derivative);

        complex_mul(c2, value, value, w);
        complex_mul(c3, c2, value, w);
        complex_mul_ui(numerator, c3, 2);
        complex_mul(t_c2, target, c2, w);
        complex_mul_ui(t_c2, t_c2, 2);
        complex_sub(numerator, numerator, t_c2);
        complex_mul(c_c, c, value, w);
        complex_add(numerator, numerator, c_c);

        complex_mul(denominator, c2, derivative, w);
        complex_mul_ui(denominator, denominator, 2);
        complex_add(denominator, denominator, value);
        complex_mul(c_d, c, derivative, w);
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

        complex_div(delta, numerator, denominator, w);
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
                evaluate_qk_with_derivative(c, k, precision, w);
            if (complex_is_zero(final_value.value)) {
                throw std::runtime_error(
                    "polynomial value vanished in refinement residual");
            }

            complex_mul_ui(c2, final_value.value, 2);
            complex_div(temp, c, c2, w);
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

std::string format_mpfr(const MpReal& value, int digits) {
    if (mpfr_zero_p(value.value) != 0) {
        return "0";
    }

    std::vector<char> buffer(static_cast<size_t>(digits) + 256);
    int written = mpfr_snprintf(buffer.data(), buffer.size(), "%.*Rg", digits,
                                value.value);
    if (written < 0) {
        throw std::runtime_error("failed to format MPFR value");
    }
    if (static_cast<size_t>(written) >= buffer.size()) {
        buffer.resize(static_cast<size_t>(written) + 1);
        written = mpfr_snprintf(buffer.data(), buffer.size(), "%.*Rg", digits,
                                value.value);
        if (written < 0) {
            throw std::runtime_error("failed to format MPFR value");
        }
    }
    return std::string(buffer.data(), static_cast<size_t>(written));
}

bool parse_mpfr_text(std::string_view text, mpfr_t out) {
    const std::string s = trim(text);
    if (s.empty()) {
        return false;
    }
    if (mpfr_set_str(out, s.c_str(), 10, MPFR_RNDN) != 0) {
        return false;
    }
    return mpfr_is_finite(out);
}

void parse_real_component(const std::string& text, mpfr_t out) {
    if (!parse_mpfr_text(text, out)) {
        throw std::runtime_error("invalid complex initial value component: '" +
                                 text + "'");
    }
}

// Accepts a+bi, a-bi, bi, i, -i, a, and also a comma-separated pair a,b.
void parse_complex_text(std::string_view text, mpfr_t re, mpfr_t im) {
    std::string s;
    for (char c : text) {
        if (std::isspace(static_cast<unsigned char>(c)) == 0) {
            s.push_back(c);
        }
    }
    if (s.empty()) {
        throw std::runtime_error("empty initial value");
    }
    if (s.front() == '(' && s.back() == ')') {
        s = s.substr(1, s.size() - 2);
    }

    const size_t comma = s.find_first_of(",;");
    if (comma != std::string::npos) {
        if (s.find_first_of(",;", comma + 1) != std::string::npos) {
            throw std::runtime_error(
                "complex initial value has too many components");
        }
        parse_real_component(s.substr(0, comma), re);
        parse_real_component(s.substr(comma + 1), im);
        return;
    }

    std::string body = s;
    bool has_i = false;
    if (!body.empty() && (body.back() == 'i' || body.back() == 'I')) {
        has_i = true;
        body.pop_back();
    }
    if (!has_i) {
        parse_real_component(body, re);
        mpfr_set_ui(im, 0, MPFR_RNDN);
        return;
    }

    if (body.empty() || body == "+") {
        mpfr_set_ui(re, 0, MPFR_RNDN);
        mpfr_set_ui(im, 1, MPFR_RNDN);
        return;
    }
    if (body == "-") {
        mpfr_set_ui(re, 0, MPFR_RNDN);
        mpfr_set_si(im, -1, MPFR_RNDN);
        return;
    }

    size_t split = std::string::npos;
    for (size_t i = body.size(); i > 0; --i) {
        const char c = body[i - 1];
        if (c != '+' && c != '-') {
            continue;
        }
        if (i == 1) {
            // A leading sign belongs to the imaginary coefficient.
            continue;
        }
        const char previous = body[i - 2];
        if (previous == 'e' || previous == 'E') {
            continue;
        }
        split = i - 1;
        break;
    }

    if (split == std::string::npos) {
        mpfr_set_ui(re, 0, MPFR_RNDN);
        parse_real_component(body, im);
        return;
    }

    const std::string re_text = body.substr(0, split);
    const std::string im_text = body.substr(split);
    parse_real_component(re_text, re);
    if (im_text == "+") {
        mpfr_set_ui(im, 1, MPFR_RNDN);
    } else if (im_text == "-") {
        mpfr_set_si(im, -1, MPFR_RNDN);
    } else {
        parse_real_component(im_text, im);
    }
}

enum class OutputPart { Both, Real, Imag };
enum class RootPart { Real, Imag };

struct Options {
    std::string radius_text = "100";
    uint64_t depth = 20;
    uint64_t sharpness = 4;
    uint64_t max_iterations = 50;
    std::optional<std::string> tolerance_text;
    uint64_t precision_bits = 256;
    fs::path output_dir = ".";
    IntPoly coefficients;
    std::optional<uint64_t> root_index;
    std::optional<std::string> root_initial_text;
    RootPart root_part = RootPart::Real;
    OutputPart part = OutputPart::Both;
    bool help = false;
    bool refine = true;
};

void append_coefficient_tokens(Options& options, const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;
    for (char c : text) {
        if (std::isspace(static_cast<unsigned char>(c)) != 0 || c == ',') {
            if (!current.empty()) {
                tokens.push_back(current);
                current.clear();
            }
        } else {
            current.push_back(c);
        }
    }
    if (!current.empty()) {
        tokens.push_back(current);
    }
    if (tokens.empty()) {
        throw std::runtime_error("empty polynomial coefficient list");
    }

    for (const std::string& token : tokens) {
        BigInt coefficient;
        if (!parse_bigint(token, coefficient.value)) {
            throw std::runtime_error(
                "polynomial coefficients must be integers; got '" + token +
                "'");
        }
        options.coefficients.push_back(std::move(coefficient));
    }
}

bool looks_like_integer_token(const std::string& text) {
    if (text.empty()) {
        return false;
    }
    size_t pos = 0;
    if (text[0] == '+' || text[0] == '-') {
        pos = 1;
    }
    if (pos == text.size()) {
        return false;
    }
    for (size_t i = pos; i < text.size(); ++i) {
        if (std::isdigit(static_cast<unsigned char>(text[i])) == 0) {
            return false;
        }
    }
    return true;
}

void print_usage(std::ostream& os) {
    os << "Usage: mandel-ray-irrational [options] a_n a_{n-1} ... a_0\n"
       << "       mandel-ray-irrational [options] --poly \"a_n ... a_0\"\n"
       << "\n"
       << "Compute points on the external ray of the Mandelbrot set at an\n"
       << "irrational angle, using MPFR arbitrary-precision arithmetic.  The\n"
       << "angle comes from a root of the integer polynomial\n"
       << "P(x) = a_n x^n + ... + a_1 x + a_0, with coefficients supplied in\n"
       << "descending order of degree.  Newton's method is run in the complex\n"
       << "plane to find a root z; the real or imaginary part of z is then\n"
       << "reduced modulo 1 to give the external angle theta in [0,1).  The\n"
       << "external ray itself always starts from c_0 = R*exp(2*pi*i*theta), as\n"
       << "in mandel-ray-mpfr; --initial does not change that iterative start.\n"
       << "\n"
       << "Options:\n"
       << "  -P, --precision BITS    MPFR mantissa precision in bits (default: 256)\n"
       << "  -R, --radius R          outer radius, R > 1 (decimal, default: 100)\n"
       << "  -D, --depth D           depth, number of radial levels (default: 20)\n"
       << "  -S, --sharpness S       number of points per level (default: 4)\n"
       << "  -L, --max-iterations N  maximum Newton iterations per point (default: 50)\n"
       << "  -t, --tolerance T       relative Newton step tolerance (default: 2^-(P-16))\n"
       << "  -o, --output-dir DIR    output directory (default: .)\n"
       << "  -c, --initial VALUE     complex initial value for Newton's method on\n"
       << "                          the polynomial P, for example \"1+2i\".\n"
       << "                          Initial values may be non-real.  If omitted,\n"
       << "                          a root is chosen automatically.\n"
       << "      --root-part PART    use the real or imaginary part of the root as\n"
       << "                          the angle: re (default) or im\n"
       << "      --part PART         output component of the ray points: re, im or\n"
       << "                          both (default: both)\n"
       << "      --root-index N      select the N-th distinct real root directly\n"
       << "                          (zero based, increasing) instead of using\n"
       << "                          Newton's method\n"
       << "      --root-initial VALUE  synonym for --initial\n"
       << "      --poly \"COEFFS\"     alternative way to pass coefficients, separated\n"
       << "                          by spaces or commas\n"
       << "      --refine            apply the Exercise 1 refinement (default)\n"
       << "      --no-refine         skip the Exercise 1 refinement\n"
       << "  -h, --help              show this help\n"
       << "\n"
       << "Coefficients may be arbitrarily large integers; a leading '+' is\n"
       << "accepted.  The CSV is written to\n"
       << "DIR/poly_<coefficients>_<root-tag>_<part>.csv.\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    bool positional_mode = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (positional_mode) {
            append_coefficient_tokens(options, arg);
            continue;
        }
        if (arg == "--") {
            positional_mode = true;
            continue;
        }
        if (arg == "-h" || arg == "--help") {
            options.help = true;
            break;
        }

        std::string name = arg;
        std::string inline_value;
        bool has_inline_value = false;
        if (!arg.empty() && arg.front() == '-' && arg != "-") {
            const size_t equals = arg.find('=');
            if (equals != std::string::npos) {
                name = arg.substr(0, equals);
                inline_value = arg.substr(equals + 1);
                has_inline_value = true;
            }
        }

        auto take_value = [&](std::string& value) {
            if (has_inline_value) {
                value = inline_value;
                return true;
            }
            if (i + 1 >= argc) {
                return false;
            }
            value = argv[++i];
            return true;
        };

        auto require_value = [&](const std::string& option_name) {
            std::string value;
            if (!take_value(value)) {
                throw std::runtime_error("missing value for " + option_name);
            }
            return value;
        };

        if (name == "--refine" || name == "--no-refine") {
            if (has_inline_value) {
                throw std::runtime_error("option " + name +
                                         " does not take a value");
            }
            options.refine = (name == "--refine");
        } else if (name == "-P" || name == "--precision") {
            const auto value = parse_unsigned(require_value(name));
            if (!value) {
                throw std::runtime_error("invalid precision");
            }
            options.precision_bits = *value;
        } else if (name == "-R" || name == "--radius") {
            const std::string value = require_value(name);
            if (trim(value).empty()) {
                throw std::runtime_error("invalid radius");
            }
            options.radius_text = value;
        } else if (name == "-D" || name == "--depth") {
            const auto value = parse_unsigned(require_value(name));
            if (!value) {
                throw std::runtime_error("invalid depth");
            }
            options.depth = *value;
        } else if (name == "-S" || name == "--sharpness") {
            const auto value = parse_unsigned(require_value(name));
            if (!value) {
                throw std::runtime_error("invalid sharpness");
            }
            options.sharpness = *value;
        } else if (name == "-L" || name == "--max-iterations") {
            const auto value = parse_unsigned(require_value(name));
            if (!value) {
                throw std::runtime_error("invalid maximum iteration count");
            }
            options.max_iterations = *value;
        } else if (name == "-t" || name == "--tolerance") {
            const std::string value = require_value(name);
            if (trim(value).empty()) {
                throw std::runtime_error("invalid tolerance");
            }
            options.tolerance_text = value;
        } else if (name == "-o" || name == "--output-dir") {
            const std::string value = require_value(name);
            if (value.empty()) {
                throw std::runtime_error("output directory must not be empty");
            }
            options.output_dir = fs::path(value);
        } else if (name == "-c" || name == "--initial" ||
                   name == "--root-initial" || name == "--initial-value") {
            const std::string value = require_value(name);
            if (trim(value).empty()) {
                throw std::runtime_error("initial value must not be empty");
            }
            options.root_initial_text = value;
        } else if (name == "--root-part" || name == "--angle-part") {
            const std::string value = trim(require_value(name));
            if (value == "re" || value == "real") {
                options.root_part = RootPart::Real;
            } else if (value == "im" || value == "imag" ||
                       value == "imaginary") {
                options.root_part = RootPart::Imag;
            } else {
                throw std::runtime_error(
                    "root part must be one of: re, im");
            }
        } else if (name == "--real" || name == "--imag" ||
                   name == "--imaginary") {
            if (has_inline_value) {
                throw std::runtime_error("option " + name +
                                         " does not take a value");
            }
            options.part = (name == "--real") ? OutputPart::Real
                                              : OutputPart::Imag;
        } else if (name == "--part" || name == "--output-part" ||
                   name == "--component") {
            const std::string value = trim(require_value(name));
            if (value == "re" || value == "real") {
                options.part = OutputPart::Real;
            } else if (value == "im" || value == "imag" ||
                       value == "imaginary") {
                options.part = OutputPart::Imag;
            } else if (value == "both" || value == "re,im") {
                options.part = OutputPart::Both;
            } else {
                throw std::runtime_error(
                    "part must be one of: re, im, both");
            }
        } else if (name == "--root-index" || name == "--root") {
            const auto value = parse_unsigned(require_value(name));
            if (!value) {
                throw std::runtime_error("invalid root index");
            }
            options.root_index = *value;
        } else if (name == "--poly" || name == "--coefficients" ||
                   name == "--coeffs" || name == "--polynomial") {
            append_coefficient_tokens(options, require_value(name));
        } else if (!arg.empty() &&
                   (arg.front() != '-' ||
                    looks_like_integer_token(arg))) {
            append_coefficient_tokens(options, arg);
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }

    return options;
}

void validate_options(const Options& options) {
    if (options.coefficients.empty()) {
        throw std::runtime_error("missing polynomial coefficients");
    }
    if (options.root_index && options.root_initial_text) {
        throw std::runtime_error(
            "--initial and --root-index cannot be used together");
    }
    if (options.depth == 0) {
        throw std::runtime_error("depth must be positive");
    }
    if (options.sharpness == 0) {
        throw std::runtime_error("sharpness must be positive");
    }
    if (options.max_iterations == 0) {
        throw std::runtime_error("maximum iterations must be positive");
    }
    if (options.precision_bits < kMinPrecision ||
        options.precision_bits > kMaxPrecision) {
        throw std::runtime_error(
            "precision must be between " + std::to_string(kMinPrecision) +
            " and " + std::to_string(kMaxPrecision) + " bits");
    }
    if (options.sharpness > kMaxPoints ||
        options.depth > kMaxPoints / options.sharpness) {
        throw std::runtime_error("depth * sharpness exceeds the limit of " +
                                 std::to_string(kMaxPoints) + " points");
    }
}

struct SelectableRoot {
    bool exact = false;
    BigRat exact_value;
    RootInterval interval;
    const IntPoly* poly = nullptr;
    uint64_t root_index = 0;
};

struct RootAnalysis {
    IntPoly full;          // squarefree polynomial of all roots
    IntPoly no_endpoints;  // full with factors x and x-1 removed
    bool has_root_zero = false;
    bool has_root_one = false;
};

// Thrown when the exact real-root rules cannot choose one root automatically.
// The caller then falls back to Newton's method from a deterministic seed.
class AutomaticRootUnavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

RootAnalysis analyze_roots(IntPoly input) {
    trim_int_poly(input);
    if (input.empty()) {
        throw std::runtime_error("polynomial must not be identically zero");
    }
    if (input.size() <= 1) {
        throw std::runtime_error("polynomial must have degree at least one");
    }

    RootAnalysis analysis;
    analysis.full = squarefree_primitive_poly(input);
    if (analysis.full.empty()) {
        throw std::runtime_error("internal error: empty squarefree polynomial");
    }

    IntPoly reduced = analysis.full;
    // Factor x (root 0).  The squarefree polynomial has this root at most once.
    if (mpz_sgn(reduced.back().value) == 0) {
        analysis.has_root_zero = true;
        reduced.pop_back();
        trim_int_poly(reduced);
    }
    // Factor x-1 (root 1).
    BigInt one;
    mpz_set_ui(one.value, 1);
    if (reduced.size() > 1 && int_poly_is_zero_at(reduced, one)) {
        analysis.has_root_one = true;
        const size_t n = reduced.size() - 1;
        IntPoly quotient;
        quotient.reserve(n);
        quotient.push_back(reduced[0]);
        for (size_t i = 1; i < n; ++i) {
            BigInt term;
            mpz_add(term.value, reduced[i].value, quotient[i - 1].value);
            quotient.push_back(std::move(term));
        }
        trim_int_poly(quotient);
        reduced = std::move(quotient);
    }

    analysis.no_endpoints = std::move(reduced);
    return analysis;
}

SelectableRoot select_automatic_root(const RootAnalysis& analysis) {
    const IntPoly& s = analysis.no_endpoints;
    const bool zero_angle = analysis.has_root_zero || analysis.has_root_one;
    if (zero_angle) {
        // The root 0 or 1 gives theta = 0.  No other root may lie in [0,1).
        if (s.size() > 1) {
            std::vector<RatPoly> sturm = build_sturm_sequence(s);
            const BigRat zero = rat_from_long(0);
            const BigRat one = rat_from_long(1);
            const uint64_t inside = real_root_count(sturm, zero, one);
            if (inside != 0) {
                throw AutomaticRootUnavailable(
                    "polynomial has several candidate roots in [0,1)");
            }
        }
        SelectableRoot result;
        result.exact = true;
        result.exact_value = rat_zero();
        result.root_index = 0;  // replaced by the caller after counting roots
        return result;
    }

    if (s.size() <= 1) {
        throw AutomaticRootUnavailable("polynomial has no real roots");
    }

    std::vector<RatPoly> sturm = build_sturm_sequence(s);
    const BigRat bound = cauchy_bound(s);
    BigRat minus_bound = bound;
    mpq_neg(minus_bound.value, minus_bound.value);
    const BigRat zero = rat_from_long(0);
    const BigRat one = rat_from_long(1);

    const uint64_t below_zero = real_root_count(sturm, minus_bound, zero);
    const uint64_t inside = real_root_count(sturm, zero, one);
    const uint64_t above_one = real_root_count(sturm, one, bound);
    const uint64_t total = below_zero + inside + above_one;

    if (total == 0) {
        throw AutomaticRootUnavailable("polynomial has no real roots");
    }

    if (inside == 1) {
        SelectableRoot result;
        result.interval = select_root_between(s, sturm, zero, one, 0);
        result.poly = &analysis.no_endpoints;
        result.root_index = below_zero;
        return result;
    }
    if (inside > 1) {
        throw AutomaticRootUnavailable(
            "polynomial has several roots in [0,1)");
    }

    if (total == 1) {
        SelectableRoot result;
        if (below_zero == 1) {
            result.interval = select_root_between(s, sturm, minus_bound, zero, 0);
            result.root_index = 0;
        } else {
            result.interval = select_root_between(s, sturm, one, bound, 0);
            result.root_index = 0;
        }
        result.poly = &analysis.no_endpoints;
        return result;
    }

    if (above_one == 1) {
        SelectableRoot result;
        result.interval = select_root_between(s, sturm, one, bound, 0);
        result.poly = &analysis.no_endpoints;
        result.root_index = below_zero;
        return result;
    }

    throw AutomaticRootUnavailable(
        "polynomial has several real roots and no unique automatic choice");
}

SelectableRoot select_indexed_root(const RootAnalysis& analysis,
                                   uint64_t index) {
    const IntPoly& s = analysis.full;
    std::vector<RatPoly> sturm = build_sturm_sequence(s);
    const BigRat bound = cauchy_bound(s);
    BigRat minus_bound = bound;
    mpq_neg(minus_bound.value, minus_bound.value);
    const uint64_t total = real_root_count(sturm, minus_bound, bound);
    if (index >= total) {
        throw std::runtime_error(
            "root index " + std::to_string(index) +
            " is out of range; polynomial has " + std::to_string(total) +
            " distinct real root(s)");
    }
    SelectableRoot result;
    result.interval =
        select_root_between(s, sturm, minus_bound, bound, index);
    result.poly = &analysis.full;
    result.root_index = index;
    return result;
}

struct AngleApproximation {
    BigRat midpoint;
    bool exact = false;
};

AngleApproximation compute_angle_approximation(const SelectableRoot& root,
                                               uint64_t precision_bits,
                                               uint64_t depth) {
    if (root.exact) {
        BigRat value = root.exact_value;
        BigInt floor_value = rat_floor(value);
        AngleApproximation result;
        result.midpoint = rat_sub_int(value, floor_value);
        result.exact = true;
        return result;
    }
    if (root.poly == nullptr) {
        throw std::runtime_error("internal error: missing root polynomial");
    }

    const IntPoly& poly = *root.poly;
    BigRat lo = root.interval.lo;
    BigRat hi = root.interval.hi;
    bool exact = root.interval.exact;
    uint64_t bits = precision_bits + depth + kPhaseGuardBits;

    for (;;) {
        refine_root(poly, lo, hi, exact, bits);
        if (exact) {
            break;
        }
        const BigInt floor_lo = rat_floor(lo);
        const BigInt floor_hi = rat_floor(hi);
        if (mpz_cmp(floor_lo.value, floor_hi.value) == 0) {
            break;
        }

        // If the interval straddles an integer, check whether that integer is
        // an exact root.  This also detects integer roots such as 0 and 1.
        bool found_integer = false;
        BigInt candidate = floor_lo;
        mpz_add_ui(candidate.value, candidate.value, 1);
        while (mpz_cmp(candidate.value, floor_hi.value) <= 0) {
            if (int_poly_is_zero_at(poly, candidate)) {
                BigRat value = rat_from_int(candidate);
                lo = value;
                hi = std::move(value);
                exact = true;
                found_integer = true;
                break;
            }
            mpz_add_ui(candidate.value, candidate.value, 1);
        }
        if (found_integer) {
            break;
        }
        bits += 64;
    }

    const BigInt floor_value = rat_floor(lo);
    AngleApproximation result;
    result.midpoint = rat_sub_int(exact ? lo : rat_mid(lo, hi), floor_value);
    result.exact = exact;
    return result;
}

// Solve P(z)=0 by Newton's method in the complex plane, then use either the
// real or the imaginary part of the root as the external angle (mod 1).  The
// working precision is raised until the fractional part has at least base_bits
// correct bits, even when the root has a large integer part.
AngleApproximation solve_angle_by_polynomial_newton(
    const IntPoly& polynomial, const std::string& initial_text,
    RootPart root_part, uint64_t base_bits) {
    if (polynomial.size() <= 1) {
        throw std::runtime_error(
            "polynomial must have degree at least one");
    }

    uint64_t working_bits = std::max<uint64_t>(base_bits + 160, 256);
    MpComplex start(static_cast<mpfr_prec_t>(working_bits));
    parse_complex_text(initial_text, start.re.value, start.im.value);
    if (!complex_is_finite(start)) {
        throw std::runtime_error("polynomial initial value is not finite");
    }

    PolynomialNewtonResult first = solve_polynomial_root_newton(
        polynomial, start, 200, static_cast<mpfr_prec_t>(working_bits));
    MpComplex root(static_cast<mpfr_prec_t>(working_bits));
    complex_set(root, first.root);
    uint64_t current_bits = working_bits;

    for (int attempt = 0; attempt < 10; ++attempt) {
        MpReal component(static_cast<mpfr_prec_t>(current_bits));
        if (root_part == RootPart::Real) {
            mpfr_set(component.value, root.re.value, MPFR_RNDN);
        } else {
            mpfr_set(component.value, root.im.value, MPFR_RNDN);
        }

        if (mpfr_zero_p(component.value) != 0) {
            AngleApproximation result;
            result.midpoint = rat_zero();
            result.exact = true;
            return result;
        }
        mpfr_exp_t exponent = mpfr_get_exp(component.value);
        const uint64_t extra_bits =
            exponent > 0 ? static_cast<uint64_t>(exponent) : 0;
        const uint64_t required_bits = base_bits + extra_bits + 160;
        if (required_bits > current_bits) {
            current_bits = required_bits;
            MpComplex next_start(static_cast<mpfr_prec_t>(current_bits));
            complex_set(next_start, root);
            PolynomialNewtonResult next = solve_polynomial_root_newton(
                polynomial, next_start, 200,
                static_cast<mpfr_prec_t>(current_bits));
            root = next.root;
            continue;
        }

        BigRat component_rat;
        mpfr_get_q(component_rat.value, component.value);
        const BigInt floor_value = rat_floor(component_rat);
        const BigRat fraction = rat_sub_int(component_rat, floor_value);

        BigRat threshold;
        mpq_set_ui(threshold.value, 1, 1);
        mpq_div_2exp(threshold.value, threshold.value,
                     static_cast<mp_bitcnt_t>(base_bits + 32));
        const BigRat one = rat_from_long(1);
        const BigRat complement = rat_sub(one, fraction);
        const bool near_zero =
            mpq_cmp(fraction.value, threshold.value) <= 0;
        const bool near_one =
            mpq_cmp(complement.value, threshold.value) <= 0;

        if ((near_zero || near_one) && attempt < 6) {
            current_bits += 256;
            MpComplex next_start(static_cast<mpfr_prec_t>(current_bits));
            complex_set(next_start, root);
            PolynomialNewtonResult next = solve_polynomial_root_newton(
                polynomial, next_start, 200,
                static_cast<mpfr_prec_t>(current_bits));
            root = next.root;
            continue;
        }

        AngleApproximation result;
        // Canonicalize a fractional part within the numerical uncertainty of
        // an integer to 0; this is the same ray and avoids output near 1.
        result.midpoint = (near_zero || near_one) ? rat_zero() : fraction;
        result.exact = false;
        return result;
    }

    throw std::runtime_error(
        "polynomial Newton root did not reach the requested precision");
}

void format_polynomial_list(const IntPoly& polynomial, std::string& csv_text,
                            std::string& file_text) {
    csv_text.clear();
    file_text.clear();
    for (size_t i = 0; i < polynomial.size(); ++i) {
        const std::string text = bigint_text(polynomial[i]);
        if (i != 0) {
            csv_text += ' ';
            file_text += '_';
        }
        csv_text += text;
        file_text += text;
    }
}

const char* part_name(OutputPart part) {
    switch (part) {
        case OutputPart::Real:
            return "re";
        case OutputPart::Imag:
            return "im";
        case OutputPart::Both:
        default:
            return "both";
    }
}

AngleApproximation exact_zero_angle() {
    AngleApproximation result;
    result.midpoint = rat_zero();
    result.exact = true;
    return result;
}

std::string initial_value_tag(const std::string& text) {
    uint64_t hash = 1469598103934665603ULL;
    for (unsigned char c : text) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ULL;
    }
    return "seed" + std::to_string(hash);
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    try {
        Options options = parse_options(argc, argv);
        if (options.help) {
            print_usage(std::cout);
            return 0;
        }
        validate_options(options);

        trim_int_poly(options.coefficients);
        if (options.coefficients.empty()) {
            throw std::runtime_error("polynomial must not be identically zero");
        }

        RootAnalysis root_analysis = analyze_roots(options.coefficients);
        const uint64_t base_bits =
            options.precision_bits + options.depth + kPhaseGuardBits;

        AngleApproximation angle;
        std::string root_tag;
        bool have_angle = false;

        auto angle_from_real_root = [&](const SelectableRoot& selected) {
            if (options.root_part == RootPart::Imag) {
                // A real root has imaginary part zero.
                return exact_zero_angle();
            }
            return compute_angle_approximation(
                selected, options.precision_bits, options.depth);
        };

        if (options.root_initial_text) {
            root_tag = initial_value_tag(*options.root_initial_text);
            try {
                angle = solve_angle_by_polynomial_newton(
                    root_analysis.full, *options.root_initial_text,
                    options.root_part, base_bits);
            } catch (const std::exception& e) {
                throw std::runtime_error(
                    "failed to solve polynomial P(z)=0 from initial value '" +
                    *options.root_initial_text + "': " + e.what());
            }
            have_angle = true;
        } else if (options.root_index) {
            SelectableRoot selected =
                select_indexed_root(root_analysis, *options.root_index);
            angle = angle_from_real_root(selected);
            root_tag = "r" + std::to_string(selected.root_index);
            have_angle = true;
        } else {
            try {
                SelectableRoot selected =
                    select_automatic_root(root_analysis);
                if (selected.exact) {
                    // For the automatic theta=0 case (root 0 or 1), the root
                    // index is the number of distinct real roots below zero.
                    const IntPoly& s = root_analysis.no_endpoints;
                    if (s.size() > 1) {
                        std::vector<RatPoly> sturm = build_sturm_sequence(s);
                        const BigRat bound = cauchy_bound(s);
                        BigRat minus_bound = bound;
                        mpq_neg(minus_bound.value, minus_bound.value);
                        const BigRat zero = rat_from_long(0);
                        selected.root_index =
                            real_root_count(sturm, minus_bound, zero);
                    } else {
                        selected.root_index = 0;
                    }
                }
                angle = angle_from_real_root(selected);
                root_tag = "r" + std::to_string(selected.root_index);
                have_angle = true;
            } catch (const AutomaticRootUnavailable& exact_error) {
                // No unique real root was selected by the exact rules.  Try
                // deterministic complex seeds for Newton's method instead.
                static const char* const kSeeds[] = {
                    "0", "1", "-1", "i", "-i", "1+i", "1-i",
                    "-1+i", "-1-i", "2", "-2", "2i", "-2i"};
                std::string last_error;
                for (const char* seed : kSeeds) {
                    try {
                        angle = solve_angle_by_polynomial_newton(
                            root_analysis.full, seed, options.root_part,
                            base_bits);
                        root_tag = "auto";
                        have_angle = true;
                        break;
                    } catch (const std::exception& e) {
                        last_error = e.what();
                    }
                }
                if (!have_angle) {
                    throw std::runtime_error(
                        "could not automatically choose a polynomial root (" +
                        std::string(exact_error.what()) +
                        "); Newton from the default initial values failed: " +
                        last_error + "; use --initial VALUE");
                }
            }
        }
        if (!have_angle) {
            throw std::runtime_error("could not determine the angle");
        }

        const mpfr_prec_t precision =
            static_cast<mpfr_prec_t>(options.precision_bits);
        const int output_digits =
            static_cast<int>(std::ceil(
                static_cast<double>(options.precision_bits) *
                0.30102999566398119521)) +
            2;

        MpReal theta_value(precision);
        mpfr_set_q(theta_value.value, angle.midpoint.value, MPFR_RNDN);
        if (!mpfr_is_finite(theta_value.value)) {
            throw std::runtime_error("angle approximation is not finite");
        }

        std::string poly_csv;
        std::string poly_file;
        format_polynomial_list(options.coefficients, poly_csv, poly_file);

        std::error_code ec;
        fs::create_directories(options.output_dir, ec);
        if (ec) {
            throw std::runtime_error("cannot create output directory '" +
                                     options.output_dir.string() + "': " +
                                     ec.message());
        }
        if (!fs::is_directory(options.output_dir, ec) || ec) {
            throw std::runtime_error("output path is not a directory: '" +
                                     options.output_dir.string() + "'");
        }

        const std::string csv_name =
            "poly_" + poly_file + "_" + root_tag + "_" +
            part_name(options.part) + ".csv";
        const fs::path final_path = options.output_dir / csv_name;
        if (fs::is_directory(final_path, ec)) {
            throw std::runtime_error("output file is a directory: '" +
                                     final_path.string() + "'");
        }
        const fs::path temporary_path =
            options.output_dir / (csv_name + ".tmp");

        MpReal radius(precision);
        if (!parse_mpfr_text(options.radius_text, radius.value)) {
            throw std::runtime_error("invalid radius");
        }
        if (mpfr_cmp_ui(radius.value, 1) <= 0) {
            throw std::runtime_error("radius must be greater than 1");
        }

        MpReal tolerance(precision);
        if (options.tolerance_text) {
            if (!parse_mpfr_text(*options.tolerance_text, tolerance.value)) {
                throw std::runtime_error("invalid tolerance");
            }
        } else {
            const uint64_t guard_bits = 16;
            const uint64_t shift = options.precision_bits - guard_bits;
            mpfr_set_ui_2exp(tolerance.value, 1,
                             -static_cast<mpfr_exp_t>(shift), MPFR_RNDN);
        }
        if (mpfr_sgn(tolerance.value) <= 0) {
            throw std::runtime_error("tolerance must be positive");
        }

        std::vector<MpReal> target_magnitudes;
        target_magnitudes.reserve(static_cast<size_t>(options.sharpness));
        for (uint64_t j = 1; j <= options.sharpness; ++j) {
            target_magnitudes.emplace_back(precision);
            MpReal exponent(precision);
            mpfr_set_ui(exponent.value, static_cast<unsigned long>(j),
                        MPFR_RNDN);
            mpfr_div_ui(exponent.value, exponent.value,
                        static_cast<unsigned long>(options.sharpness),
                        MPFR_RNDN);
            mpfr_ui_sub(exponent.value, 1, exponent.value, MPFR_RNDN);
            mpfr_exp2(exponent.value, exponent.value, MPFR_RNDN);
            mpfr_pow(target_magnitudes.back().value, radius.value,
                     exponent.value, MPFR_RNDN);
            if (!mpfr_is_finite(target_magnitudes.back().value)) {
                throw std::runtime_error(
                    "target magnitude is not finite; radius is too large");
            }
        }

        try {
            std::ofstream out(temporary_path,
                              std::ios::out | std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("cannot open output file '" +
                                         temporary_path.string() + "'");
            }
            out.imbue(std::locale::classic());
            out << "poly,theta,m,k,j,r";
            if (options.part != OutputPart::Imag) {
                out << ",re";
            }
            if (options.part != OutputPart::Real) {
                out << ",im";
            }
            out << ",newton_iterations,refine_iterations,refined,residual\n";

            const std::string theta_text =
                format_mpfr(theta_value, output_digits);

            // The external-ray iteration always starts from
            // c_0 = R*exp(2*pi*i*theta), as in the reference algorithm.
            MpComplex c(precision);
            set_unit_complex_from_phase(c, angle.midpoint, precision);
            mpfr_mul(c.re.value, c.re.value, radius.value, MPFR_RNDN);
            mpfr_mul(c.im.value, c.im.value, radius.value, MPFR_RNDN);
            if (!complex_is_finite(c)) {
                throw std::runtime_error(
                    "initial value is not finite; radius is too large");
            }

            bool refinement_warning_printed = false;

            for (uint64_t k = 1; k <= options.depth; ++k) {
                BigRat scaled = rat_scale_pow2(angle.midpoint, k);
                BigInt phase_floor = rat_floor(scaled);
                BigRat phase = rat_sub_int(scaled, phase_floor);
                MpComplex phase_unit(precision);
                set_unit_complex_from_phase(phase_unit, phase, precision);

                for (uint64_t j = 1; j <= options.sharpness; ++j) {
                    const uint64_t m =
                        (k - 1) * options.sharpness + j;

                    MpReal r(precision);
                    MpReal exponent(precision);
                    mpfr_set_ui(exponent.value, static_cast<unsigned long>(m),
                                MPFR_RNDN);
                    mpfr_div_ui(exponent.value, exponent.value,
                                static_cast<unsigned long>(options.sharpness),
                                MPFR_RNDN);
                    mpfr_neg(exponent.value, exponent.value, MPFR_RNDN);
                    mpfr_exp2(exponent.value, exponent.value, MPFR_RNDN);
                    mpfr_pow(r.value, radius.value, exponent.value, MPFR_RNDN);
                    if (!mpfr_is_finite(r.value)) {
                        throw std::runtime_error(
                            "radial parameter is not finite");
                    }

                    MpComplex target(precision);
                    complex_mul_real(target, target_magnitudes[j - 1],
                                     phase_unit);
                    if (!complex_is_finite(target)) {
                        throw std::runtime_error("target value is not finite");
                    }

                    NewtonResult basic = [&]() {
                        try {
                            return solve_basic(c, target, k,
                                               options.max_iterations, tolerance,
                                               precision);
                        } catch (const std::exception& e) {
                            throw std::runtime_error(
                                "Newton failed at m=" + std::to_string(m) +
                                ", k=" + std::to_string(k) +
                                ", j=" + std::to_string(j) + ": " + e.what());
                        }
                    }();

                    NewtonResult refined = basic;
                    bool refined_applied = false;
                    if (options.refine) {
                        try {
                            refined = solve_refined(
                                basic.c, target, k, options.max_iterations,
                                tolerance, precision);
                            refined_applied = true;
                        } catch (const std::exception& e) {
                            if (!refinement_warning_printed) {
                                std::cerr
                                    << "mandel-ray-irrational: warning: "
                                       "Exercise 1 refinement skipped at m="
                                    << m << ", k=" << k << ", j=" << j
                                    << "; using the original point: "
                                    << e.what() << '\n';
                                refinement_warning_printed = true;
                            }
                            refined = basic;
                            refined_applied = false;
                        }
                    }
                    c = refined.c;

                    out << poly_csv << ',' << theta_text << ',' << m << ','
                        << k << ',' << j
                        << ',' << format_mpfr(r, output_digits);
                    if (options.part != OutputPart::Imag) {
                        out << ',' << format_mpfr(c.re, output_digits);
                    }
                    if (options.part != OutputPart::Real) {
                        out << ',' << format_mpfr(c.im, output_digits);
                    }
                    out << ',' << basic.iterations << ','
                        << (refined_applied ? refined.iterations : 0) << ','
                        << (refined_applied ? 1 : 0) << ','
                        << format_mpfr(refined.residual, output_digits) << '\n';
                    if (!out) {
                        throw std::runtime_error(
                            "failed while writing CSV data");
                    }
                }
            }

            out.flush();
            if (!out) {
                throw std::runtime_error("failed while flushing CSV data");
            }
            out.close();
            if (!out) {
                throw std::runtime_error("failed while closing CSV data");
            }

            fs::rename(temporary_path, final_path, ec);
            if (ec) {
                std::error_code remove_error;
                if (fs::exists(final_path, remove_error) &&
                    !fs::is_directory(final_path, remove_error)) {
                    fs::remove(final_path, remove_error);
                    if (!remove_error) {
                        ec.clear();
                        fs::rename(temporary_path, final_path, ec);
                    }
                }
            }
            if (ec) {
                throw std::runtime_error("cannot write output file '" +
                                         final_path.string() + "': " +
                                         ec.message());
            }
        } catch (...) {
            std::error_code ignored;
            fs::remove(temporary_path, ignored);
            throw;
        }

        std::cout << final_path.string() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "mandel-ray-irrational: error: " << e.what() << '\n'
                  << "Try 'mandel-ray-irrational --help' for usage.\n";
        return 1;
    }
}
