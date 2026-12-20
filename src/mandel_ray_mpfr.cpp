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
#include <locale>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kMaxPoints = 10000000;
constexpr uint64_t kMinPrecision = 32;
constexpr uint64_t kMaxPrecision = 1000000;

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

struct Angle {
    BigInt num;
    BigInt den;
};

Angle parse_angle(std::string_view text) {
    const std::string s = trim(text);
    const size_t slash = s.find('/');
    if (slash == std::string::npos || s.find('/', slash + 1) != std::string::npos) {
        throw std::runtime_error("angle must be a fraction p/q, for example 1/3");
    }

    const std::string numerator_text =
        trim(std::string_view(s).substr(0, slash));
    const std::string denominator_text =
        trim(std::string_view(s).substr(slash + 1));

    Angle angle;
    if (!parse_bigint(numerator_text, angle.num.value) ||
        !parse_bigint(denominator_text, angle.den.value)) {
        throw std::runtime_error("angle must be a fraction p/q with integer p and q");
    }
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
    mpz_divexact(angle.num.value, angle.num.value, divisor.value);
    mpz_divexact(angle.den.value, angle.den.value, divisor.value);
    return angle;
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

void complex_mul_real(MpComplex& out, const MpReal& scalar, const MpComplex& value) {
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

// Returns phase numerator of t_k = 2^k theta as num/den in [0,1).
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
// for symmetric rays.
void set_unit_complex(MpComplex& out, const BigInt& num, const BigInt& den,
                      mpfr_prec_t precision) {
    if (mpz_cmp_ui(num.value, 0) == 0 || mpz_cmp_ui(den.value, 1) == 0) {
        complex_set_ui(out, 1, 0);
        return;
    }

    BigInt twice_num;
    mpz_mul_ui(twice_num.value, num.value, 2);
    if (mpz_cmp(twice_num.value, den.value) == 0) {
        mpfr_set_si(out.re.value, -1, MPFR_RNDN);
        mpfr_set_ui(out.im.value, 0, MPFR_RNDN);
        return;
    }

    BigInt four_num;
    mpz_mul_ui(four_num.value, num.value, 4);
    if (mpz_cmp(four_num.value, den.value) == 0) {
        mpfr_set_ui(out.re.value, 0, MPFR_RNDN);
        mpfr_set_ui(out.im.value, 1, MPFR_RNDN);
        return;
    }

    BigInt three_den;
    mpz_mul_ui(three_den.value, den.value, 3);
    if (mpz_cmp(four_num.value, three_den.value) == 0) {
        mpfr_set_ui(out.re.value, 0, MPFR_RNDN);
        mpfr_set_si(out.im.value, -1, MPFR_RNDN);
        return;
    }

    MpReal rational(precision);
    MpReal denominator(precision);
    MpReal theta(precision);
    MpReal pi(precision);

    mpfr_set_z(rational.value, num.value, MPFR_RNDN);
    mpfr_set_z(denominator.value, den.value, MPFR_RNDN);
    mpfr_div(rational.value, rational.value, denominator.value, MPFR_RNDN);
    mpfr_const_pi(pi.value, MPFR_RNDN);
    mpfr_mul_ui(pi.value, pi.value, 2, MPFR_RNDN);
    mpfr_mul(theta.value, rational.value, pi.value, MPFR_RNDN);
    mpfr_sin_cos(out.im.value, out.re.value, theta.value, MPFR_RNDN);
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

struct Options {
    std::string radius_text = "100";
    uint64_t depth = 20;
    uint64_t sharpness = 4;
    uint64_t max_iterations = 50;
    std::optional<std::string> tolerance_text;
    uint64_t precision_bits = 256;
    fs::path output_dir = ".";
    Angle angle;
    bool have_angle = false;
    bool help = false;
    bool refine = true;
};

void print_usage(std::ostream& os) {
    os << "Usage: mandel-ray-mpfr [options] p/q\n"
       << "\n"
       << "Compute points on the external ray of the Mandelbrot set at the\n"
       << "normalized angle p/q using the algorithm in doc/mandel-exray.pdf,\n"
       << "with MPFR arbitrary-precision arithmetic. The original Newton solve is\n"
       << "followed by the higher-precision refinement from Exercise 1 (enabled\n"
       << "by default).\n"
       << "\n"
       << "Options:\n"
       << "  -P, --precision BITS    MPFR mantissa precision in bits (default: 256)\n"
       << "  -R, --radius R          outer radius, R > 1 (decimal, default: 100)\n"
       << "  -D, --depth D           depth, number of radial levels (default: 20)\n"
       << "  -S, --sharpness S       number of points per level (default: 4)\n"
       << "  -L, --max-iterations N  maximum Newton iterations per point (default: 50)\n"
       << "  -t, --tolerance T       relative Newton step tolerance (default: 2^-(P-16))\n"
       << "  -o, --output-dir DIR    output directory (default: .)\n"
       << "      --refine            apply the Exercise 1 refinement (default)\n"
       << "      --no-refine         skip the Exercise 1 refinement\n"
       << "  -h, --help              show this help\n"
       << "\n"
       << "p and q may be arbitrarily large integers. The reduced fraction p/q is\n"
       << "used for the angle. The CSV is written to DIR/<p>_<q>.csv, for example\n"
       << "1/3 -> 1_3.csv.\n";
}

void set_angle(Options& options, const std::string& text) {
    if (options.have_angle) {
        throw std::runtime_error("more than one angle was given");
    }
    options.angle = parse_angle(text);
    options.have_angle = true;
}

Options parse_options(int argc, char** argv) {
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--") {
            for (++i; i < argc; ++i) {
                set_angle(options, argv[i]);
            }
            break;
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
        } else if (!arg.empty() &&
                   (arg.front() != '-' ||
                    arg.find('/') != std::string::npos)) {
            // A leading minus is allowed here so that an angle such as
            // -1/3 can be passed directly.
            set_angle(options, arg);
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }

    return options;
}

void validate_options(const Options& options) {
    if (!options.have_angle) {
        throw std::runtime_error("missing angle p/q");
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

        const mpfr_prec_t precision =
            static_cast<mpfr_prec_t>(options.precision_bits);
        const int output_digits =
            static_cast<int>(std::ceil(
                static_cast<double>(options.precision_bits) * 0.30102999566398119521)) +
            2;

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
            // Sixteen guard bits below the requested precision.
            const uint64_t guard_bits = 16;
            const uint64_t shift = options.precision_bits - guard_bits;
            mpfr_set_ui_2exp(tolerance.value, 1,
                             -static_cast<mpfr_exp_t>(shift), MPFR_RNDN);
        }
        if (mpfr_sgn(tolerance.value) <= 0) {
            throw std::runtime_error("tolerance must be positive");
        }

        const Angle& angle = options.angle;
        const std::string p_text = bigint_text(angle.num);
        const std::string q_text = bigint_text(angle.den);
        const std::string angle_text = p_text + "/" + q_text;
        const std::string csv_name = p_text + "_" + q_text + ".csv";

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

        const fs::path final_path = options.output_dir / csv_name;
        if (fs::is_directory(final_path, ec)) {
            throw std::runtime_error("output file is a directory: '" +
                                     final_path.string() + "'");
        }
        const fs::path temporary_path =
            options.output_dir / (csv_name + ".tmp");

        // |t_m| = R^(2^(1-j/S)), independent of k.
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
            out << "angle,p,q,m,k,j,r,re,im,newton_iterations,"
                   "refine_iterations,refined,residual\n";

            // Initial value c_0 = R exp(2*pi*i*theta).
            MpComplex c(precision);
            set_unit_complex(c, angle.num, angle.den, precision);
            mpfr_mul(c.re.value, c.re.value, radius.value, MPFR_RNDN);
            mpfr_mul(c.im.value, c.im.value, radius.value, MPFR_RNDN);
            if (!complex_is_finite(c)) {
                throw std::runtime_error(
                    "initial value is not finite; radius is too large");
            }

            bool refinement_warning_printed = false;

            for (uint64_t k = 1; k <= options.depth; ++k) {
                BigInt phase_num;
                compute_phase_numerator(angle, k, phase_num);
                MpComplex phase(precision);
                set_unit_complex(phase, phase_num, angle.den, precision);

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
                    complex_mul_real(target, target_magnitudes[j - 1], phase);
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
                                    << "mandel-ray-mpfr: warning: Exercise 1 "
                                       "refinement skipped at m="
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

                    out << angle_text << ',' << p_text << ',' << q_text
                        << ',' << m << ',' << k << ',' << j << ','
                        << format_mpfr(r, output_digits) << ','
                        << format_mpfr(c.re, output_digits) << ','
                        << format_mpfr(c.im, output_digits) << ','
                        << basic.iterations << ','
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
                // On platforms where rename cannot replace an existing file,
                // remove the old regular file and try once more.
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
        std::cerr << "mandel-ray-mpfr: error: " << e.what() << '\n'
                  << "Try 'mandel-ray-mpfr --help' for usage.\n";
        return 1;
    }
}
