#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace {

namespace fs = std::filesystem;
using Complex = std::complex<double>;

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr uint64_t kMaxPoints = 10000000;

struct Angle {
    uint64_t num = 0;
    uint64_t den = 1;

    std::string text() const {
        return std::to_string(num) + "/" + std::to_string(den);
    }
};

struct Options {
    double radius = 100.0;
    uint64_t depth = 20;
    uint64_t sharpness = 4;
    uint64_t max_iterations = 50;
    double tolerance = 1e-15;
    fs::path output_dir = ".";
    Angle angle;
    bool have_angle = false;
    bool help = false;
    bool refine = true;
};

struct NewtonResult {
    Complex c;
    uint64_t iterations = 0;
    double residual = 0.0;
};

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

std::optional<long long> parse_signed(std::string_view text) {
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

    long long value = 0;
    const char* first = s.data();
    const char* last = s.data() + s.size();
    const auto result = std::from_chars(first, last, value, 10);
    if (result.ec != std::errc{} || result.ptr != last) {
        return std::nullopt;
    }
    return value;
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

std::optional<double> parse_real(std::string_view text) {
    std::string s = trim(text);
    if (s.empty()) {
        return std::nullopt;
    }

    char* end = nullptr;
    const double value = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(value)) {
        return std::nullopt;
    }
    return value;
}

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
    const auto numerator = parse_signed(numerator_text);
    const auto denominator = parse_signed(denominator_text);
    if (!numerator || !denominator) {
        throw std::runtime_error("angle must be a fraction p/q with integer p and q");
    }
    if (*denominator == 0) {
        throw std::runtime_error("angle denominator must not be zero");
    }

    const bool p_negative = *numerator < 0;
    const bool q_negative = *denominator < 0;
    const uint64_t p_abs = p_negative
                               ? 0ULL - static_cast<uint64_t>(*numerator)
                               : static_cast<uint64_t>(*numerator);
    const uint64_t q_abs = q_negative
                               ? 0ULL - static_cast<uint64_t>(*denominator)
                               : static_cast<uint64_t>(*denominator);

    uint64_t num = p_abs % q_abs;
    if ((p_negative != q_negative) && num != 0) {
        num = q_abs - num;
    }

    const uint64_t g = std::gcd(num, q_abs);
    return Angle{num / g, q_abs / g};
}

uint64_t add_mod(uint64_t a, uint64_t b, uint64_t mod) {
    // a, b < mod <= 2^63, so mod - b is positive and no addition can overflow.
    if (a >= mod - b) {
        return a - (mod - b);
    }
    return a + b;
}

uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t mod) {
    a %= mod;
    b %= mod;
    uint64_t result = 0;
    while (b != 0) {
        if ((b & 1U) != 0) {
            result = add_mod(result, a, mod);
        }
        b >>= 1U;
        if (b != 0) {
            a = add_mod(a, a, mod);
        }
    }
    return result;
}

uint64_t pow_mod(uint64_t base, uint64_t exponent, uint64_t mod) {
    if (mod == 1) {
        return 0;
    }
    uint64_t result = 1 % mod;
    base %= mod;
    while (exponent != 0) {
        if ((exponent & 1U) != 0) {
            result = mul_mod(result, base, mod);
        }
        base = mul_mod(base, base, mod);
        exponent >>= 1U;
    }
    return result;
}

// Returns the phase of t_k = 2^k theta as a fraction num/den in [0,1).
uint64_t phase_numerator(const Angle& angle, uint64_t k) {
    if (angle.den == 1) {
        return 0;
    }
    const uint64_t power = pow_mod(2 % angle.den, k, angle.den);
    return mul_mod(angle.num, power, angle.den);
}

// Exact values for the four cardinal directions avoid sin(pi) ~= 1e-16
// noise for symmetric rays such as theta = 1/2.
Complex unit_complex(uint64_t num, uint64_t den) {
    if (num == 0 || den == 1) {
        return Complex{1.0, 0.0};
    }
    if (den % 2 == 0 && num == den / 2) {
        return Complex{-1.0, 0.0};
    }
    if (den % 4 == 0) {
        const uint64_t quarter = den / 4;
        if (num == quarter) {
            return Complex{0.0, 1.0};
        }
        if (num == 3 * quarter) {
            return Complex{0.0, -1.0};
        }
    }

    const double phi =
        2.0 * kPi * (static_cast<double>(num) / static_cast<double>(den));
    return Complex{std::cos(phi), std::sin(phi)};
}

bool is_finite(const Complex& z) {
    return std::isfinite(z.real()) && std::isfinite(z.imag());
}

Complex evaluate_qk(const Complex& c, uint64_t k) {
    Complex value = c;
    for (uint64_t i = 0; i < k; ++i) {
        value = value * value + c;
    }
    return value;
}

struct QValue {
    Complex value;
    Complex derivative;
};

QValue evaluate_qk_with_derivative(const Complex& c, uint64_t k) {
    Complex value = c;              // C_0 = c
    Complex derivative{1.0, 0.0};   // D_0 = 1

    // Apply the recurrence k times:
    //   D_{i+1} = 2 D_i C_i + 1
    //   C_{i+1} = C_i^2 + c
    // so C_k = q_c^k(c) and D_k = (q_c^k)'(c).
    for (uint64_t i = 0; i < k; ++i) {
        derivative = 2.0 * derivative * value + Complex{1.0, 0.0};
        value = value * value + c;
        if (!is_finite(value) || !is_finite(derivative)) {
            throw std::runtime_error("non-finite value in Newton iteration");
        }
    }
    return QValue{value, derivative};
}

NewtonResult newton(Complex c, const Complex& t, uint64_t k,
                    uint64_t max_iterations, double tolerance) {
    for (uint64_t iteration = 1; iteration <= max_iterations; ++iteration) {
        const QValue q = evaluate_qk_with_derivative(c, k);

        if (std::abs(q.derivative) == 0.0) {
            throw std::runtime_error("zero derivative in Newton iteration");
        }

        const Complex delta = (q.value - t) / q.derivative;
        if (!is_finite(delta)) {
            throw std::runtime_error("non-finite Newton step");
        }
        const double step = std::abs(delta);
        const Complex next = c - delta;
        if (!is_finite(next)) {
            throw std::runtime_error("non-finite parameter in Newton iteration");
        }
        c = next;

        if (step <= tolerance * std::max(1.0, std::abs(c))) {
            const Complex final_value = evaluate_qk(c, k);
            if (!is_finite(final_value)) {
                throw std::runtime_error("non-finite residual after Newton iteration");
            }
            return NewtonResult{c, iteration, std::abs(final_value - t)};
        }
    }

    throw std::runtime_error("Newton did not converge within " +
                             std::to_string(max_iterations) + " iterations");
}

// Exercise 1 of the note: refine the solution of q_c^k(c) = t by solving
//
//   F(c) = C + c / (2 C) - t = 0,   C = q_c^k(c),
//
// with the Newton map
//
//   N(c) = c - (2 C^3 - 2 t C^2 + c C) / (2 C^2 D + C - c D),
//
// where D = (q_c^k)'(c).  This uses the degree-3 approximation of the
// Böttcher coordinate to obtain a more accurate point on the external ray.
NewtonResult refine_exercise1(Complex c, const Complex& t, uint64_t k,
                              uint64_t max_iterations, double tolerance) {
    for (uint64_t iteration = 1; iteration <= max_iterations; ++iteration) {
        const QValue q = evaluate_qk_with_derivative(c, k);
        const Complex c_squared = q.value * q.value;
        const Complex numerator =
            2.0 * q.value * c_squared - 2.0 * t * c_squared + c * q.value;
        const Complex denominator =
            2.0 * c_squared * q.derivative + q.value - c * q.derivative;

        if (!is_finite(numerator) || !is_finite(denominator)) {
            throw std::runtime_error("non-finite value in refinement iteration");
        }
        if (std::abs(denominator) == 0.0) {
            throw std::runtime_error("zero derivative in refinement iteration");
        }

        const Complex delta = numerator / denominator;
        if (!is_finite(delta)) {
            throw std::runtime_error("non-finite refinement step");
        }
        const double step = std::abs(delta);
        const Complex next = c - delta;
        if (!is_finite(next)) {
            throw std::runtime_error("non-finite parameter in refinement iteration");
        }
        c = next;

        if (step <= tolerance * std::max(1.0, std::abs(c))) {
            const Complex final_value = evaluate_qk(c, k);
            if (!is_finite(final_value)) {
                throw std::runtime_error("non-finite value after refinement");
            }
            if (std::abs(final_value) == 0.0) {
                throw std::runtime_error("zero value in refinement residual");
            }
            const Complex residual_value =
                final_value + c / (2.0 * final_value) - t;
            if (!is_finite(residual_value)) {
                throw std::runtime_error("non-finite refinement residual");
            }
            return NewtonResult{c, iteration, std::abs(residual_value)};
        }
    }

    throw std::runtime_error("refinement did not converge within " +
                             std::to_string(max_iterations) + " iterations");
}

void print_usage(std::ostream& os) {
    os << "Usage: mandel-ray [options] p/q\n"
       << "\n"
       << "Compute points on the external ray of the Mandelbrot set at the\n"
       << "normalized angle p/q (0 <= p/q < 1) using the algorithm in\n"
       << "doc/mandel-exray.pdf. The original Newton solve is followed by\n"
       << "the higher-precision refinement from Exercise 1 (enabled by default).\n"
       << "\n"
       << "Options:\n"
       << "  -R, --radius R          outer radius, R > 1 (default: 100)\n"
       << "  -D, --depth D           depth, number of radial levels (default: 20)\n"
       << "  -S, --sharpness S       number of points per level (default: 4)\n"
       << "  -L, --max-iterations N  maximum Newton iterations per point (default: 50)\n"
       << "  -t, --tolerance T       relative Newton step tolerance (default: 1e-15)\n"
       << "  -o, --output-dir DIR    output directory (default: .)\n"
       << "      --refine            apply the Exercise 1 refinement (default)\n"
       << "      --no-refine         skip the Exercise 1 refinement\n"
       << "  -h, --help              show this help\n"
       << "\n"
       << "The reduced fraction p/q is used for the angle. The CSV is written to\n"
       << "DIR/<p>_<q>.csv, for example 1/3 -> 1_3.csv.\n";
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
                throw std::runtime_error("option " + name + " does not take a value");
            }
            options.refine = (name == "--refine");
        } else if (name == "-R" || name == "--radius") {
            const auto value = parse_real(require_value(name));
            if (!value) {
                throw std::runtime_error("invalid radius");
            }
            options.radius = *value;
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
            const auto value = parse_real(require_value(name));
            if (!value) {
                throw std::runtime_error("invalid tolerance");
            }
            options.tolerance = *value;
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
    if (!(options.radius > 1.0)) {
        throw std::runtime_error("radius must be greater than 1");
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
    if (!(options.tolerance > 0.0)) {
        throw std::runtime_error("tolerance must be positive");
    }
    if (options.sharpness > kMaxPoints ||
        options.depth > kMaxPoints / options.sharpness) {
        throw std::runtime_error("depth * sharpness exceeds the limit of " +
                                 std::to_string(kMaxPoints) + " points");
    }
}

double clean_zero(double value) {
    return value == 0.0 ? 0.0 : value;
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

        const Angle& angle = options.angle;
        const std::string angle_text = angle.text();
        const std::string csv_name =
            std::to_string(angle.num) + "_" + std::to_string(angle.den) + ".csv";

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

        try {
            std::ofstream out(temporary_path,
                              std::ios::out | std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("cannot open output file '" +
                                         temporary_path.string() + "'");
            }
            out.imbue(std::locale::classic());
            out << "angle,p,q,m,k,j,r,re,im,newton_iterations,refine_iterations,refined,residual\n";
            out << std::setprecision(17) << std::defaultfloat;

            // Initial value c_0 = R exp(2*pi*i*theta).
            Complex c = options.radius * unit_complex(angle.num, angle.den);
            if (!is_finite(c)) {
                throw std::runtime_error("initial value is not finite; radius is too large");
            }
            bool refinement_warning_printed = false;

            for (uint64_t k = 1; k <= options.depth; ++k) {
                for (uint64_t j = 1; j <= options.sharpness; ++j) {
                    const uint64_t m = (k - 1) * options.sharpness + j;

                    // r_m = R^(2^(-m/S)).
                    const double r = std::pow(
                        options.radius,
                        std::exp2(-static_cast<double>(m) /
                                  static_cast<double>(options.sharpness)));

                    // |t_m| = r_m^(2^k) = R^(2^(1-j/S)), and
                    // arg(t_m) = 2*pi*theta*2^k.
                    const double t_magnitude = std::pow(
                        options.radius,
                        std::exp2(1.0 - static_cast<double>(j) /
                                            static_cast<double>(options.sharpness)));
                    if (!std::isfinite(r) || !std::isfinite(t_magnitude)) {
                        throw std::runtime_error(
                            "radial parameter or target magnitude is not finite");
                    }

                    const uint64_t phase_num = phase_numerator(angle, k);
                    const Complex phase = unit_complex(phase_num, angle.den);
                    const Complex target = t_magnitude * phase;
                    if (!is_finite(target)) {
                        throw std::runtime_error("target value is not finite");
                    }

                    NewtonResult basic;
                    try {
                        basic = newton(c, target, k, options.max_iterations,
                                       options.tolerance);
                    } catch (const std::exception& e) {
                        throw std::runtime_error(
                            "Newton failed at m=" + std::to_string(m) +
                            ", k=" + std::to_string(k) +
                            ", j=" + std::to_string(j) + ": " + e.what());
                    }

                    NewtonResult refined = basic;
                    bool refined_applied = false;
                    if (options.refine) {
                        try {
                            refined = refine_exercise1(
                                basic.c, target, k, options.max_iterations,
                                options.tolerance);
                            refined_applied = true;
                        } catch (const std::exception& e) {
                            if (!refinement_warning_printed) {
                                std::cerr
                                    << "mandel-ray: warning: Exercise 1 refinement "
                                       "skipped at m="
                                    << m << ", k=" << k << ", j=" << j
                                    << "; using the original point: " << e.what()
                                    << '\n';
                                refinement_warning_printed = true;
                            }
                            refined = basic;
                            refined_applied = false;
                        }
                    }
                    c = refined.c;

                    out << angle_text << ',' << angle.num << ',' << angle.den
                        << ',' << m << ',' << k << ',' << j << ','
                        << clean_zero(r) << ',' << clean_zero(c.real()) << ','
                        << clean_zero(c.imag()) << ',' << basic.iterations
                        << ','
                        << (refined_applied ? refined.iterations : 0)
                        << ',' << (refined_applied ? 1 : 0)
                        << ',' << clean_zero(refined.residual) << '\n';
                    if (!out) {
                        throw std::runtime_error("failed while writing CSV data");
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
        std::cerr << "mandel-ray: error: " << e.what() << '\n'
                  << "Try 'mandel-ray --help' for usage.\n";
        return 1;
    }
}
