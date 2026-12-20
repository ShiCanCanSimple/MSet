#include <mpfr.h>
#include <gmp.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <locale>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kMinPrecision = 32;
constexpr uint64_t kMaxPrecision = 1000000;
constexpr uint64_t kMaxCombinatorialPeriod = 1024;
constexpr uint64_t kMaxOrbitSteps = 100000;
constexpr std::size_t kTrajectoryTailPoints = 32;
constexpr std::size_t kNewtonSeeds = 8;
constexpr uint64_t kMaxNewtonIterations = 1000000;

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

std::string lower_ascii(std::string text) {
    for (char& ch : text) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    return text;
}

bool ends_with(const std::string& text, const std::string& suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) ==
               0;
}

bool is_landpoint_name(const std::string& filename) {
    const std::string lower = lower_ascii(filename);
    return ends_with(lower, "_landpoin.csv") ||
           ends_with(lower, "_landpoint.csv");
}

std::string path_key(const fs::path& path) {
    std::error_code ec;
    const fs::path absolute = fs::absolute(path, ec);
    if (ec) {
        return path.lexically_normal().string();
    }
    return absolute.lexically_normal().string();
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

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (quoted) {
            if (ch == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    field.push_back('"');
                    ++i;
                } else {
                    quoted = false;
                }
            } else {
                field.push_back(ch);
            }
        } else if (ch == '"') {
            quoted = true;
        } else if (ch == ',') {
            fields.push_back(field);
            field.clear();
        } else {
            field.push_back(ch);
        }
    }
    fields.push_back(field);
    return fields;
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

Angle parse_angle(std::string_view text) {
    const std::string s = trim(text);
    const std::size_t slash = s.find('/');
    if (slash == std::string::npos ||
        s.find('/', slash + 1) != std::string::npos) {
        throw std::runtime_error(
            "angle must be a fraction p/q, for example 1/3");
    }
    const std::string numerator_text =
        trim(std::string_view(s).substr(0, slash));
    const std::string denominator_text =
        trim(std::string_view(s).substr(slash + 1));
    Angle angle;
    if (!parse_bigint(numerator_text, angle.num.value) ||
        !parse_bigint(denominator_text, angle.den.value)) {
        throw std::runtime_error(
            "angle must be a fraction p/q with integer p and q");
    }
    normalize_angle(angle);
    return angle;
}

bool angle_from_filename(const fs::path& path, Angle& angle) {
    const std::string stem = path.stem().string();
    const std::size_t underscore = stem.rfind('_');
    if (underscore == std::string::npos || underscore == 0 ||
        underscore + 1 >= stem.size()) {
        return false;
    }
    const std::string left = stem.substr(0, underscore);
    const std::string right = stem.substr(underscore + 1);
    Angle parsed;
    if (!parse_bigint(left, parsed.num.value) ||
        !parse_bigint(right, parsed.den.value)) {
        return false;
    }
    if (mpz_sgn(parsed.den.value) == 0) {
        return false;
    }
    normalize_angle(parsed);
    angle = std::move(parsed);
    return true;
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

struct TrajectoryData {
    Angle angle;
    std::deque<MpComplex> last_points;
    uint64_t row_count = 0;
};

int find_column(const std::vector<std::string>& header,
                const std::vector<std::string>& names) {
    for (std::size_t i = 0; i < header.size(); ++i) {
        const std::string field = lower_ascii(trim(header[i]));
        for (const std::string& name : names) {
            if (field == name) {
                return static_cast<int>(i);
            }
        }
    }
    return -1;
}

bool load_trajectory_csv(const fs::path& path, mpfr_prec_t precision,
                         TrajectoryData& trajectory, std::string& error) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        error = "cannot open file";
        return false;
    }

    trajectory = TrajectoryData{};
    bool header_found = false;
    int angle_column = -1;
    int p_column = -1;
    int q_column = -1;
    int re_column = -1;
    int im_column = -1;
    bool angle_parsed = false;
    Angle angle;
    std::string line;
    std::size_t line_number = 0;

    while (std::getline(input, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        std::vector<std::string> fields = split_csv_line(line);
        if (!header_found) {
            if (!fields.empty() && fields[0].size() >= 3 &&
                static_cast<unsigned char>(fields[0][0]) == 0xEF &&
                static_cast<unsigned char>(fields[0][1]) == 0xBB &&
                static_cast<unsigned char>(fields[0][2]) == 0xBF) {
                fields[0].erase(0, 3);
            }
            angle_column = find_column(fields, {"angle"});
            p_column = find_column(fields, {"p"});
            q_column = find_column(fields, {"q"});
            re_column = find_column(fields, {"re", "x"});
            im_column = find_column(fields, {"im", "y"});
            if (re_column < 0 || im_column < 0) {
                error = "CSV header does not contain re/im (or x/y) columns";
                return false;
            }
            header_found = true;
            continue;
        }

        if (re_column >= static_cast<int>(fields.size()) ||
            im_column >= static_cast<int>(fields.size())) {
            error = "row " + std::to_string(line_number) +
                    " has too few columns";
            return false;
        }

        MpComplex point(precision);
        if (!parse_mpfr_text(fields[re_column], point.re.value) ||
            !parse_mpfr_text(fields[im_column], point.im.value)) {
            error = "row " + std::to_string(line_number) +
                    " has a non-finite or non-numeric coordinate";
            return false;
        }
        if (trajectory.last_points.size() >= kTrajectoryTailPoints) {
            trajectory.last_points.pop_front();
        }
        trajectory.last_points.push_back(point);
        ++trajectory.row_count;

        if (!angle_parsed) {
            try {
                if (angle_column >= 0) {
                    if (angle_column >= static_cast<int>(fields.size())) {
                        error = "row " + std::to_string(line_number) +
                                " has no angle field";
                        return false;
                    }
                    angle = parse_angle(fields[angle_column]);
                    angle_parsed = true;
                } else if (p_column >= 0 && q_column >= 0) {
                    if (p_column >= static_cast<int>(fields.size()) ||
                        q_column >= static_cast<int>(fields.size())) {
                        error = "row " + std::to_string(line_number) +
                                " has no p/q fields";
                        return false;
                    }
                    Angle parsed;
                    if (!parse_bigint(fields[p_column], parsed.num.value) ||
                        !parse_bigint(fields[q_column], parsed.den.value)) {
                        error = "row " + std::to_string(line_number) +
                                " has an invalid p/q angle";
                        return false;
                    }
                    normalize_angle(parsed);
                    angle = std::move(parsed);
                    angle_parsed = true;
                }
            } catch (const std::exception& e) {
                error = "row " + std::to_string(line_number) + ": " +
                        e.what();
                return false;
            }
        }
    }

    if (!header_found) {
        error = "empty CSV file";
        return false;
    }
    if (trajectory.row_count == 0) {
        error = "CSV file contains no data rows";
        return false;
    }
    if (!angle_parsed) {
        if (!angle_from_filename(path, angle)) {
            error =
                "CSV has no angle/p/q columns and the filename is not p_q.csv";
            return false;
        }
    }
    trajectory.angle = std::move(angle);
    return true;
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

LandingResult compute_landing(const TrajectoryData& trajectory,
                              uint64_t max_iterations,
                              const MpReal& tolerance,
                              const MpReal& check_tolerance,
                              const MpReal& residual_limit) {
    const mpfr_prec_t precision =
        mpfr_get_prec(trajectory.last_points.back().re.value);
    const AngleInfo info = compute_angle_info(trajectory.angle);
    const MpComplex& last_point = trajectory.last_points.back();
    const std::vector<MpComplex> seeds =
        make_newton_seeds(trajectory.last_points, precision);
    std::vector<Candidate> candidates;

    if (info.periodic) {
        const PeriodicCombo combo =
            compute_periodic_combo(trajectory.angle, info, precision);
        std::vector<MpComplex> units;
        units.reserve(static_cast<std::size_t>(info.period));
        BigInt phase;
        mpz_set(phase.value, trajectory.angle.num.value);
        for (uint64_t j = 0; j < info.period; ++j) {
            MpComplex unit(precision);
            set_unit_complex(unit, phase, trajectory.angle.den, precision);
            units.push_back(unit);
            mpz_mul_2exp(phase.value, phase.value, 1);
            mpz_mod(phase.value, phase.value, trajectory.angle.den.value);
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
        kneading_symbols(trajectory.angle, info.preperiod + info.period);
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

struct Options {
    uint64_t precision_bits = 256;
    uint64_t max_iterations = 100;
    std::optional<std::string> tolerance_text;
    std::optional<fs::path> output_dir;
    bool help = false;
    std::vector<std::string> inputs;
};

void print_usage(std::ostream& output) {
    output
        << "Usage: mandel-ray-landpoint [options] <trajectory.csv | dir> [...]\n"
        << "\n"
        << "Compute the landing point of each external ray identified by a\n"
        << "trajectory CSV file (or by every trajectory CSV in a directory),\n"
        << "using MPFR arbitrary-precision arithmetic and the algebraic\n"
        << "equations determined by the rational angle. Each trajectory file\n"
        << "produces one <p>_<q>_landpoin.csv file.\n"
        << "\n"
        << "Options:\n"
        << "  -P, --precision BITS    MPFR mantissa precision in bits (default: 256)\n"
        << "  -L, --max-iterations N  maximum Newton iterations (default: 100)\n"
        << "  -t, --tolerance T       Newton step tolerance (default: 2^-(P-16))\n"
        << "  -o, --output-dir DIR    output directory (default: alongside input)\n"
        << "  -h, --help              show this help\n"
        << "\n"
        << "For a direction directory, only direct *.csv children are scanned;\n"
        << "files ending in _landpoin.csv or _landpoint.csv are skipped.\n"
        << "The target angle is read from the CSV's angle (or p/q) column, or\n"
        << "from a p_q.csv filename when those columns are absent.\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    bool options_enabled = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (options_enabled && arg == "--") {
            options_enabled = false;
            continue;
        }
        if (options_enabled && (arg == "-h" || arg == "--help")) {
            options.help = true;
            break;
        }
        if (!options_enabled || arg.empty() || arg.front() != '-') {
            options.inputs.push_back(arg);
            continue;
        }

        std::string name = arg;
        std::string inline_value;
        bool has_inline_value = false;
        const std::size_t equals = arg.find('=');
        if (equals != std::string::npos) {
            name = arg.substr(0, equals);
            inline_value = arg.substr(equals + 1);
            has_inline_value = true;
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
                throw std::runtime_error("missing value for " +
                                         option_name);
            }
            return value;
        };

        if (name == "-P" || name == "--precision") {
            const auto value = parse_unsigned(require_value(name));
            if (!value) {
                throw std::runtime_error("invalid precision");
            }
            options.precision_bits = *value;
        } else if (name == "-L" || name == "--max-iterations") {
            const auto value = parse_unsigned(require_value(name));
            if (!value) {
                throw std::runtime_error(
                    "invalid maximum iteration count");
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
                throw std::runtime_error(
                    "output directory must not be empty");
            }
            options.output_dir = fs::path(value);
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }
    return options;
}

void validate_options(const Options& options) {
    if (options.inputs.empty()) {
        throw std::runtime_error(
            "no trajectory CSV file or directory was given");
    }
    if (options.precision_bits < kMinPrecision ||
        options.precision_bits > kMaxPrecision) {
        throw std::runtime_error(
            "precision must be between " + std::to_string(kMinPrecision) +
            " and " + std::to_string(kMaxPrecision) + " bits");
    }
    if (options.max_iterations == 0 ||
        options.max_iterations > kMaxNewtonIterations) {
        throw std::runtime_error(
            "maximum iterations must be between 1 and " +
            std::to_string(kMaxNewtonIterations));
    }
}

std::vector<fs::path> collect_input_files(const Options& options,
                                          std::vector<std::string>& warnings) {
    std::vector<fs::path> files;
    std::set<std::string> seen;
    auto add_file = [&](const fs::path& path) {
        const std::string key = path_key(path);
        if (seen.insert(key).second) {
            files.push_back(path);
        }
    };

    for (const std::string& argument : options.inputs) {
        const fs::path input(argument);
        std::error_code ec;
        const fs::file_status status = fs::status(input, ec);
        if (ec) {
            warnings.push_back(input.string() + ": " + ec.message());
            continue;
        }
        if (!fs::exists(status)) {
            warnings.push_back(input.string() + ": path does not exist");
            continue;
        }
        if (fs::is_directory(status)) {
            std::vector<fs::path> local;
            std::error_code iter_ec;
            fs::directory_iterator it(input, iter_ec);
            if (iter_ec) {
                warnings.push_back(input.string() + ": " +
                                   iter_ec.message());
                continue;
            }
            const fs::directory_iterator end;
            for (; it != end; it.increment(iter_ec)) {
                if (iter_ec) {
                    warnings.push_back(input.string() + ": " +
                                       iter_ec.message());
                    break;
                }
                std::error_code entry_ec;
                if (!it->is_regular_file(entry_ec) || entry_ec) {
                    continue;
                }
                const std::string filename =
                    it->path().filename().string();
                if (lower_ascii(it->path().extension().string()) !=
                    ".csv") {
                    continue;
                }
                if (is_landpoint_name(filename)) {
                    continue;
                }
                local.push_back(it->path());
            }
            std::sort(local.begin(), local.end());
            if (local.empty()) {
                warnings.push_back(input.string() +
                                   ": no trajectory CSV files in directory");
            }
            for (const fs::path& path : local) {
                add_file(path);
            }
        } else if (fs::is_regular_file(status)) {
            if (is_landpoint_name(input.filename().string())) {
                warnings.push_back(input.string() +
                                   ": skipping landing-point output file");
                continue;
            }
            add_file(input);
        } else {
            warnings.push_back(input.string() +
                               ": not a regular file or directory");
        }
    }
    return files;
}

void write_landing_csv(const fs::path& final_path, const Angle& angle,
                       const LandingResult& result, int digits) {
    const std::string p_text = bigint_text(angle.num);
    const std::string q_text = bigint_text(angle.den);
    const std::string angle_text = p_text + "/" + q_text;
    const std::string type = result.periodic ? "parabolic" : "misiurewicz";

    std::error_code ec;
    if (fs::is_directory(final_path, ec) && !ec) {
        throw std::runtime_error("output file is a directory: '" +
                                 final_path.string() + "'");
    }
    fs::path temporary_path = final_path;
    temporary_path += ".tmp";

    std::ofstream out(temporary_path,
                      std::ios::out | std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open output file '" +
                                 temporary_path.string() + "'");
    }
    out.imbue(std::locale::classic());
    out << "angle,p,q,type,angle_preperiod,angle_period,cycle_period,"
           "re,im,newton_iterations,residual\n";
    out << angle_text << ',' << p_text << ',' << q_text << ',' << type << ','
        << result.angle_preperiod << ',' << result.angle_period << ','
        << result.cycle_period << ','
        << format_mpfr(result.c.re, digits) << ','
        << format_mpfr(result.c.im, digits) << ','
        << result.iterations << ','
        << format_mpfr(result.residual, digits) << '\n';
    out.flush();
    if (!out) {
        out.close();
        fs::remove(temporary_path, ec);
        throw std::runtime_error("failed while writing CSV data");
    }
    out.close();
    fs::rename(temporary_path, final_path, ec);
    if (ec) {
        fs::remove(temporary_path, ec);
        throw std::runtime_error("cannot rename temporary output file '" +
                                 temporary_path.string() + "' to '" +
                                 final_path.string() + "'");
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::vector<std::string> warnings;
    try {
        const Options options = parse_options(argc, argv);
        if (options.help) {
            print_usage(std::cout);
            return 0;
        }
        validate_options(options);

        const mpfr_prec_t precision =
            static_cast<mpfr_prec_t>(options.precision_bits);
        const int output_digits =
            static_cast<int>(std::ceil(
                static_cast<double>(options.precision_bits) *
                0.30102999566398119521)) +
            2;

        MpReal tolerance(precision);
        if (options.tolerance_text) {
            if (!parse_mpfr_text(*options.tolerance_text,
                                 tolerance.value)) {
                throw std::runtime_error("invalid tolerance");
            }
        } else {
            const uint64_t guard_bits = 16;
            const uint64_t shift =
                options.precision_bits > guard_bits
                    ? options.precision_bits - guard_bits
                    : 1;
            mpfr_set_ui_2exp(tolerance.value, 1,
                             -static_cast<mpfr_exp_t>(shift), MPFR_RNDN);
        }
        if (mpfr_sgn(tolerance.value) <= 0) {
            throw std::runtime_error("tolerance must be positive");
        }

        const uint64_t check_bits =
            std::max<uint64_t>(16, options.precision_bits / 2);
        MpReal check_tolerance(precision);
        mpfr_set_ui_2exp(check_tolerance.value, 1,
                         -static_cast<mpfr_exp_t>(check_bits), MPFR_RNDN);
        const uint64_t residual_bits =
            std::max<uint64_t>(8, options.precision_bits / 4);
        MpReal residual_limit(precision);
        mpfr_set_ui_2exp(residual_limit.value, 1,
                         -static_cast<mpfr_exp_t>(residual_bits), MPFR_RNDN);

        if (options.output_dir) {
            std::error_code ec;
            fs::create_directories(*options.output_dir, ec);
            if (ec) {
                throw std::runtime_error(
                    "cannot create output directory '" +
                    options.output_dir->string() + "': " + ec.message());
            }
            if (!fs::is_directory(*options.output_dir, ec) || ec) {
                throw std::runtime_error(
                    "output path is not a directory: '" +
                    options.output_dir->string() + "'");
            }
        }

        const std::vector<fs::path> files =
            collect_input_files(options, warnings);
        for (const std::string& warning : warnings) {
            std::cerr << "mandel-ray-landpoint: warning: " << warning
                      << '\n';
        }
        if (files.empty()) {
            std::cerr << "mandel-ray-landpoint: no trajectory CSV files "
                         "to process\n";
            return 1;
        }

        std::set<std::string> output_keys;
        std::size_t successes = 0;
        std::size_t failures = 0;
        for (const fs::path& file : files) {
            try {
                TrajectoryData trajectory;
                std::string error;
                if (!load_trajectory_csv(file, precision, trajectory,
                                         error)) {
                    throw std::runtime_error(error);
                }

                const std::string p_text = bigint_text(trajectory.angle.num);
                const std::string q_text = bigint_text(trajectory.angle.den);
                const std::string output_name =
                    p_text + "_" + q_text + "_landpoin.csv";
                fs::path output_dir;
                if (options.output_dir) {
                    output_dir = *options.output_dir;
                } else {
                    output_dir = file.parent_path();
                    if (output_dir.empty()) {
                        output_dir = ".";
                    }
                }
                const fs::path final_path = output_dir / output_name;
                const std::string output_key = path_key(final_path);
                if (!output_keys.insert(output_key).second) {
                    throw std::runtime_error(
                        "another input already produces '" +
                        final_path.string() + "'");
                }

                const LandingResult result = compute_landing(
                    trajectory, options.max_iterations, tolerance,
                    check_tolerance, residual_limit);
                write_landing_csv(final_path, trajectory.angle, result,
                                  output_digits);
                std::cout << final_path.string() << '\n';
                ++successes;
            } catch (const std::exception& e) {
                ++failures;
                std::cerr << "mandel-ray-landpoint: " << file.string()
                          << ": " << e.what() << '\n';
            }
        }
        std::cerr << "mandel-ray-landpoint: wrote " << successes
                  << " landing-point file(s)";
        if (failures != 0) {
            std::cerr << ", failed " << failures;
        }
        std::cerr << '\n';
        return successes == 0 ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "mandel-ray-landpoint: " << e.what() << '\n';
        return 1;
    }
}
