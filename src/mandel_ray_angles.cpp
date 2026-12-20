#include <gmpxx.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

// Limits are deliberately of the same order as those of mandel-ray-landpoint.
// The partner-angle computation for a periodic angle is linear in its period,
// and the primitive-portrait search is quadratic in the worst case.
constexpr uint64_t kMaxCombinatorialPeriod = 1024;
constexpr uint64_t kMaxOrbitSteps = 100000;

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

bool parse_bigint(const std::string& text, mpz_class& out) {
    if (text.empty()) {
        return false;
    }
    std::size_t pos = 0;
    if (text[0] == '+' || text[0] == '-') {
        pos = 1;
    }
    if (pos == text.size()) {
        return false;
    }
    for (std::size_t i = pos; i < text.size(); ++i) {
        if (std::isdigit(static_cast<unsigned char>(text[i])) == 0) {
            return false;
        }
    }
    return mpz_set_str(out.get_mpz_t(), text.c_str(), 10) == 0;
}

struct Angle {
    mpz_class num; // 0 <= num < den
    mpz_class den; // positive
};

void normalize(Angle& angle) {
    if (angle.den == 0) {
        throw std::runtime_error("angle denominator must not be zero");
    }
    if (angle.den < 0) {
        angle.den = -angle.den;
        angle.num = -angle.num;
    }
    angle.num %= angle.den;
    if (angle.num < 0) {
        angle.num += angle.den;
    }
    mpz_class divisor;
    mpz_gcd(divisor.get_mpz_t(), angle.num.get_mpz_t(),
            angle.den.get_mpz_t());
    if (divisor != 1) {
        angle.num /= divisor;
        angle.den /= divisor;
    }
}

Angle parse_angle(std::string_view text) {
    const std::string s = trim(text);
    if (s.empty()) {
        throw std::runtime_error("empty angle");
    }

    Angle angle;
    const std::size_t slash = s.find('/');
    if (slash == std::string::npos) {
        // An integer is accepted as a shorthand for n/1.
        if (!parse_bigint(s, angle.num)) {
            throw std::runtime_error(
                "angle must be an exact rational p/q or an integer");
        }
        angle.den = 1;
    } else {
        if (s.find('/', slash + 1) != std::string::npos) {
            throw std::runtime_error(
                "angle must be a single fraction p/q");
        }
        const std::string numerator_text =
            trim(std::string_view(s).substr(0, slash));
        const std::string denominator_text =
            trim(std::string_view(s).substr(slash + 1));
        if (!parse_bigint(numerator_text, angle.num) ||
            !parse_bigint(denominator_text, angle.den)) {
            throw std::runtime_error(
                "angle must be an exact rational p/q with integer p and q");
        }
    }
    normalize(angle);
    return angle;
}

bool angle_less(const Angle& a, const Angle& b) {
    return a.num * b.den < b.num * a.den;
}

bool angle_equal(const Angle& a, const Angle& b) {
    return a.num == b.num && a.den == b.den;
}

Angle half(const Angle& angle) {
    Angle result;
    result.num = angle.num;
    result.den = angle.den * 2;
    normalize(result);
    return result;
}

Angle half_plus_half(const Angle& angle) {
    Angle result;
    result.num = angle.num + angle.den;
    result.den = angle.den * 2;
    normalize(result);
    return result;
}

Angle double_angle(const Angle& angle) {
    Angle result;
    result.num = angle.num * 2;
    result.den = angle.den;
    normalize(result);
    return result;
}

bool in_open_arc(const Angle& x, const Angle& a, const Angle& b) {
    // This is the open interval (a,b) in the usual linear order, where
    // a < b are the two preimages of the input angle.
    return angle_less(a, x) && angle_less(x, b);
}

void print_angle(const Angle& angle) {
    std::cout << angle.num.get_str(10) << '/' << angle.den.get_str(10)
              << '\n';
}

struct AngleInfo {
    bool periodic = false;
    uint64_t preperiod = 0;
    uint64_t period = 1;
};

uint64_t order_of_two(const mpz_class& modulus, uint64_t limit) {
    if (modulus == 1) {
        return 1;
    }
    mpz_class x = 2;
    x %= modulus;
    uint64_t order = 1;
    while (x != 1) {
        x *= 2;
        x %= modulus;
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
    if (mpz_odd_p(angle.den.get_mpz_t()) != 0) {
        info.periodic = true;
        info.preperiod = 0;
        info.period = order_of_two(angle.den, kMaxCombinatorialPeriod);
        return info;
    }

    const mp_bitcnt_t preperiod = mpz_scan1(angle.den.get_mpz_t(), 0);
    if (preperiod > kMaxOrbitSteps) {
        throw std::runtime_error(
            "angle preperiod exceeds the supported limit of " +
            std::to_string(kMaxOrbitSteps));
    }
    mpz_class odd_part = angle.den;
    mpz_tdiv_q_2exp(odd_part.get_mpz_t(), odd_part.get_mpz_t(), preperiod);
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

// The kneading sequence of theta is the itinerary of theta, 2 theta, ...
// with respect to the two open arcs cut out by theta/2 and (theta+1)/2.
// The arc containing 0 is 0, the other arc is 1, and the endpoints are *.
std::vector<char> kneading_symbols(const Angle& theta, uint64_t count) {
    mpz_class numerator_plus_denominator = theta.num + theta.den;
    mpz_class x = theta.num;
    mpz_class twice;
    std::vector<char> symbols;
    symbols.reserve(static_cast<std::size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        twice = x * 2;
        if (twice == theta.num || twice == numerator_plus_denominator) {
            symbols.push_back('*');
        } else if (theta.num < twice &&
                   twice < numerator_plus_denominator) {
            symbols.push_back('1');
        } else {
            symbols.push_back('0');
        }
        x = twice % theta.den;
    }
    return symbols;
}

uint64_t minimal_period_of_tail(const std::vector<char>& symbols,
                                uint64_t preperiod, uint64_t period) {
    for (uint64_t candidate = 1; candidate <= period; ++candidate) {
        if (period % candidate != 0) {
            continue;
        }
        bool repeats = true;
        for (uint64_t i = candidate; i < period; ++i) {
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

std::vector<Angle> angle_orbit(const Angle& start, uint64_t length) {
    std::vector<Angle> orbit;
    orbit.reserve(static_cast<std::size_t>(length));
    Angle current = start;
    for (uint64_t i = 0; i < length; ++i) {
        orbit.push_back(current);
        current = double_angle(current);
    }
    return orbit;
}

// Given a periodic angle theta, return the other angle theta' such that the
// parameter rays at theta and theta' form a leaf of the quadratic minor
// lamination (equivalently: they land together at a parabolic parameter).
//
// This is the partner-angle algorithm: pull back the strictly preperiodic
// preimage of theta along the orbit of theta, always staying on the same side
// of the diameter {theta/2, (theta+1)/2}; the first n binary digits of the
// resulting angle form the period of the partner.
Angle partner_angle(const Angle& theta) {
    if (theta.num == 0) {
        // 0 and 1 are the two expansions of the same ray at c = 1/4.
        return theta;
    }

    const AngleInfo info = compute_angle_info(theta);
    const uint64_t n = info.period;
    const std::vector<Angle> orbit = angle_orbit(theta, n);

    const Angle a = half(theta);
    const Angle b = half_plus_half(theta);

    // Of the two preimages a and b, exactly one is strictly preperiodic:
    // the one whose reduced denominator is even.
    Angle preimage;
    if (mpz_odd_p(a.den.get_mpz_t()) == 0) {
        preimage = a;
    } else {
        preimage = b;
    }

    // Start at the periodic preimage 2^(n-1) theta, and pull back until
    // theta is reached.  At each step choose the preimage in the same open
    // arc of the diameter as the corresponding point of theta's orbit.
    for (uint64_t step = 1; step < n; ++step) {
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

    mpz_class power_two;
    mpz_ui_pow_ui(power_two.get_mpz_t(), 2,
                  static_cast<unsigned long>(n));
    const mpz_class denominator = power_two - 1;
    const Angle scaled = preimage;
    mpz_class numerator = denominator * scaled.num;
    // Round (2^n - 1) * preimage to the nearest integer.  Ties cannot occur
    // for the angles produced here; half-up is a convenient definite rule.
    mpz_class twice_numerator = 2 * numerator;
    twice_numerator += scaled.den;
    mpz_class twice_denominator = 2 * scaled.den;
    const mpz_class rounded = twice_numerator / twice_denominator;

    Angle partner;
    partner.num = rounded;
    partner.den = denominator;
    normalize(partner);
    return partner;
}

bool strictly_between(const Angle& x, const Angle& a, const Angle& b) {
    return (angle_less(a, x) && angle_less(x, b)) ||
           (angle_less(b, x) && angle_less(x, a));
}

// Return every external angle landing at the same boundary point as theta.
std::vector<Angle> landing_angles(const Angle& theta) {
    const AngleInfo info = compute_angle_info(theta);
    std::vector<Angle> result;

    if (info.periodic) {
        // A periodic parameter ray lands at a parabolic parameter.  Every
        // such parameter is the landing point of exactly two parameter rays,
        // the two characteristic rays of the parabolic orbit.
        result.push_back(theta);
        const Angle partner = partner_angle(theta);
        if (!angle_equal(partner, theta)) {
            result.push_back(partner);
        }
        std::sort(result.begin(), result.end(), angle_less);
        return result;
    }

    // Strictly preperiodic: theta lands at a Misiurewicz point.
    const uint64_t preperiod = info.preperiod;
    const uint64_t period = info.period;
    const std::vector<Angle> orbit =
        angle_orbit(theta, preperiod + period);
    const std::vector<char> symbols =
        kneading_symbols(theta, preperiod + period);
    const uint64_t kneading_period =
        minimal_period_of_tail(symbols, preperiod, period);
    const uint64_t rays_per_point = period / kneading_period;

    std::vector<Angle> current;

    if (rays_per_point > 1) {
        // The critical value falls onto a satellite orbit portrait.  The
        // period-n orbit of D^preperiod(theta) is partitioned into
        // kneading_period groups of rays_per_point rays.  The group at the
        // landing point of D^preperiod(theta) consists of indices 0 mod k.
        for (uint64_t i = 0; i < period; i += kneading_period) {
            current.push_back(orbit[preperiod + i]);
        }
    } else {
        // The periodic portrait is trivial or primitive.  It is primitive
        // exactly when theta lies strictly in the angle sector of one of the
        // characteristic leaves (alpha, partner(alpha)) of the orbit.
        bool primitive = false;
        uint64_t characteristic_index = 0;
        Angle characteristic_partner;
        for (uint64_t j = 0; j < period; ++j) {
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
            // All pairs in the primitive portrait are forward images of the
            // characteristic pair.  In particular, the companion of
            // alpha_0 is obtained by rotating the characteristic partner
            // forward by period - characteristic_index steps.
            Angle companion = characteristic_partner;
            const uint64_t shift =
                (period - characteristic_index) % period;
            for (uint64_t i = 0; i < shift; ++i) {
                companion = double_angle(companion);
            }
            current.push_back(orbit[preperiod]);
            current.push_back(companion);
        } else {
            current.push_back(orbit[preperiod]);
        }
    }

    // Pull the collection of rays at f^preperiod(c) back to the critical
    // value.  For each step, the two preimages of every angle are separated
    // by the diameter {theta/2, (theta+1)/2}; select the side that contains
    // the known orbit angle D^i(theta).
    const Angle a = half(theta);
    const Angle b = half_plus_half(theta);
    for (uint64_t i = preperiod; i-- > 0;) {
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

void print_help(std::ostream& out) {
    out << "Usage: mandel-ray-angles <angle>\n"
        << "       mandel-ray-angles -h | --help\n\n"
        << "Given one exact rational external angle p/q, output all external\n"
        << "angles of the Mandelbrot set landing at the same boundary point,\n"
        << "one angle per line.\n\n"
        << "  p/q   exact rational angle; an integer is also accepted\n\n"
        << "Periodic angles (odd reduced denominator) land at parabolic\n"
        << "parameters; exactly two parameter rays land there (one ray at\n"
        << "c = 1/4, represented by angle 0 = 1).  Strictly preperiodic angles\n"
        << "(even reduced denominator) land at Misiurewicz points, which may\n"
        << "have any positive number of landing rays.\n\n"
        << "Examples:\n"
        << "  mandel-ray-angles 9/56    # 9/56, 11/56, 15/56\n"
        << "  mandel-ray-angles 25/56   # 25/56, 31/56\n"
        << "  mandel-ray-angles 1/3     # 1/3, 2/3\n\n"
        << "Limits: period <= " << kMaxCombinatorialPeriod
        << ", preperiod + 1 + period <= " << kMaxOrbitSteps << ".\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string angle_text;
        bool have_angle = false;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "-h" || argument == "--help") {
                print_help(std::cout);
                return 0;
            }
            if (argument.size() > 1 && argument[0] == '-') {
                throw std::runtime_error("unknown option: " + argument);
            }
            if (have_angle) {
                throw std::runtime_error(
                    "expected exactly one angle argument");
            }
            angle_text = argument;
            have_angle = true;
        }
        if (!have_angle) {
            print_help(std::cerr);
            return 2;
        }

        const Angle theta = parse_angle(angle_text);
        const std::vector<Angle> angles = landing_angles(theta);
        for (const Angle& angle : angles) {
            print_angle(angle);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "mandel-ray-angles: " << error.what() << '\n';
        return 1;
    }
}
