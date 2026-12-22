#include "mandelbrot_render.h"

#include <gmp.h>
#include <mpfr.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace mandelbrot {
namespace {

constexpr int kAutoMinIterations = 256;
constexpr int kAutoMaxIterations = 8192;
constexpr double kAutoIterationScale = 100.0;
constexpr double kAutoIterationsPerZoom = 64.0;

template <typename Real>
float escape_value(Real c_re, Real c_im, int max_iterations) {
    Real z_re = static_cast<Real>(0.0);
    Real z_im = static_cast<Real>(0.0);
    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        const Real next_re = z_re * z_re - z_im * z_im + c_re;
        const Real next_im = static_cast<Real>(2.0) * z_re * z_im + c_im;
        z_re = next_re;
        z_im = next_im;

        const Real radius_squared = z_re * z_re + z_im * z_im;
        if (!(radius_squared <= static_cast<Real>(4.0))) {
            // Continuous iteration count.  It removes most of the visible
            // banding that a raw integer count would produce.
            const double radius = static_cast<double>(radius_squared);
            if (std::isfinite(radius) && radius > 0.0) {
                const double log_abs = 0.5 * std::log(radius);
                const double smooth =
                    static_cast<double>(iteration) + 1.0 - std::log2(log_abs);
                if (std::isfinite(smooth)) {
                    return static_cast<float>(std::max(0.5, smooth));
                }
            }
            return static_cast<float>(iteration);
        }
    }
    return 0.0f;
}

void summarize(EscapeField& field) {
    double minimum = 0.0;
    double maximum = 0.0;
    std::size_t escaped = 0;
    for (float value : field.values) {
        if (!(value > 0.0f)) {
            continue;
        }
        if (escaped == 0) {
            minimum = maximum = static_cast<double>(value);
        } else {
            minimum = std::min(minimum, static_cast<double>(value));
            maximum = std::max(maximum, static_cast<double>(value));
        }
        ++escaped;
    }
    field.min_escape = static_cast<float>(minimum);
    field.max_escape = static_cast<float>(maximum);
    field.escaped_pixels = escaped;
}

bool valid_request(const RenderRequest& request) {
    return request.width > 0 && request.height > 0 &&
           std::isfinite(request.left) && std::isfinite(request.top) &&
           std::isfinite(request.pixel_width) &&
           std::isfinite(request.pixel_height) && request.pixel_width > 0.0 &&
           request.pixel_height > 0.0 && request.max_iterations > 0;
}

template <typename Body>
void parallel_for_rows(int height, Body&& body) {
    if (height <= 0) {
        return;
    }
    unsigned int thread_count = std::thread::hardware_concurrency();
    if (thread_count == 0) {
        thread_count = 1;
    }
    thread_count = std::min<unsigned int>(
        thread_count, static_cast<unsigned int>(height));

    std::atomic<int> next_row{0};
    auto worker = [&]() {
        for (;;) {
            const int y = next_row.fetch_add(1, std::memory_order_relaxed);
            if (y >= height) {
                return;
            }
            body(y);
        }
    };

    if (thread_count <= 1) {
        worker();
        return;
    }

    std::vector<std::thread> threads;
    threads.reserve(thread_count - 1);
    for (unsigned int i = 1; i < thread_count; ++i) {
        threads.emplace_back(worker);
    }
    worker();
    for (std::thread& thread : threads) {
        thread.join();
    }
}

template <typename Real>
bool fill_escape_cpu_native(const RenderRequest& request,
                            std::vector<float>& values) {
    const int width = request.width;
    const int height = request.height;
    const int max_iterations = request.max_iterations;
    values.assign(static_cast<std::size_t>(width) *
                      static_cast<std::size_t>(height),
                  0.0f);

    const Real left = static_cast<Real>(request.left);
    const Real top = static_cast<Real>(request.top);
    const Real pixel_width = static_cast<Real>(request.pixel_width);
    const Real pixel_height = static_cast<Real>(request.pixel_height);
    const Real half = static_cast<Real>(0.5);

    parallel_for_rows(height, [&](int y) {
        const Real c_im =
            top - (static_cast<Real>(y) + half) * pixel_height;
        const std::size_t row =
            static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
        for (int x = 0; x < width; ++x) {
            const Real c_re =
                left + (static_cast<Real>(x) + half) * pixel_width;
            values[row + static_cast<std::size_t>(x)] =
                escape_value<Real>(c_re, c_im, max_iterations);
        }
    });
    return true;
}

class MpfrReal {
public:
    explicit MpfrReal(mpfr_prec_t precision) {
        mpfr_init2(value_, precision);
    }

    ~MpfrReal() {
        mpfr_clear(value_);
    }

    MpfrReal(const MpfrReal&) = delete;
    MpfrReal& operator=(const MpfrReal&) = delete;

    mpfr_ptr get() {
        return value_;
    }

    mpfr_srcptr get() const {
        return value_;
    }

private:
    mpfr_t value_;
};

struct MpfrRect {
    explicit MpfrRect(mpfr_prec_t precision)
        : left(precision), top(precision), pixel_width(precision),
          pixel_height(precision), half_pixel_width(precision),
          half_pixel_height(precision) {}

    MpfrReal left;
    MpfrReal top;
    MpfrReal pixel_width;
    MpfrReal pixel_height;
    MpfrReal half_pixel_width;
    MpfrReal half_pixel_height;
};

struct MpfrWorkspace {
    explicit MpfrWorkspace(mpfr_prec_t precision)
        : c_re(precision), c_im(precision), z_re(precision), z_im(precision),
          re_squared(precision), im_squared(precision), next_re(precision),
          next_im(precision), cross(precision), radius_squared(precision) {}

    MpfrReal c_re;
    MpfrReal c_im;
    MpfrReal z_re;
    MpfrReal z_im;
    MpfrReal re_squared;
    MpfrReal im_squared;
    MpfrReal next_re;
    MpfrReal next_im;
    MpfrReal cross;
    MpfrReal radius_squared;
};

bool load_mpfr_coordinate(mpfr_ptr target, const std::string& text,
                          double fallback) {
    if (text.empty()) {
        mpfr_set_d(target, fallback, MPFR_RNDN);
        return true;
    }
    return mpfr_set_str(target, text.c_str(), 10, MPFR_RNDN) == 0;
}

bool load_mpfr_rect(const RenderRequest& request, MpfrRect& rect) {
    return load_mpfr_coordinate(rect.left.get(), request.left_text,
                                request.left) &&
           load_mpfr_coordinate(rect.top.get(), request.top_text,
                                request.top) &&
           load_mpfr_coordinate(rect.pixel_width.get(),
                                request.pixel_width_text,
                                request.pixel_width) &&
           load_mpfr_coordinate(rect.pixel_height.get(),
                                request.pixel_height_text,
                                request.pixel_height);
}

float escape_value_mpfr(MpfrWorkspace& workspace, int max_iterations) {
    mpfr_set_zero(workspace.z_re.get(), 0);
    mpfr_set_zero(workspace.z_im.get(), 0);
    // z = 0, so both cached squares start at zero as well.
    mpfr_set_zero(workspace.re_squared.get(), 0);
    mpfr_set_zero(workspace.im_squared.get(), 0);

    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        // Reuse z_re^2 and z_im^2 from the previous radius check: they are
        // the squares of the current z, so each iteration needs only one
        // extra multiplication for z_re * z_im.
        mpfr_sub(workspace.next_re.get(), workspace.re_squared.get(),
                 workspace.im_squared.get(), MPFR_RNDN);
        mpfr_add(workspace.next_re.get(), workspace.next_re.get(),
                 workspace.c_re.get(), MPFR_RNDN);

        mpfr_mul(workspace.cross.get(), workspace.z_re.get(),
                 workspace.z_im.get(), MPFR_RNDN);
        mpfr_mul_ui(workspace.cross.get(), workspace.cross.get(), 2,
                    MPFR_RNDN);
        mpfr_add(workspace.next_im.get(), workspace.cross.get(),
                 workspace.c_im.get(), MPFR_RNDN);

        mpfr_set(workspace.z_re.get(), workspace.next_re.get(), MPFR_RNDN);
        mpfr_set(workspace.z_im.get(), workspace.next_im.get(), MPFR_RNDN);
        mpfr_sqr(workspace.re_squared.get(), workspace.z_re.get(),
                 MPFR_RNDN);
        mpfr_sqr(workspace.im_squared.get(), workspace.z_im.get(),
                 MPFR_RNDN);
        mpfr_add(workspace.radius_squared.get(),
                 workspace.re_squared.get(), workspace.im_squared.get(),
                 MPFR_RNDN);

        if (mpfr_cmp_ui(workspace.radius_squared.get(), 4) > 0) {
            const double radius =
                mpfr_get_d(workspace.radius_squared.get(), MPFR_RNDN);
            if (std::isfinite(radius) && radius > 0.0) {
                const double log_abs = 0.5 * std::log(radius);
                const double smooth =
                    static_cast<double>(iteration) + 1.0 - std::log2(log_abs);
                if (std::isfinite(smooth)) {
                    return static_cast<float>(std::max(0.5, smooth));
                }
            }
            return static_cast<float>(iteration);
        }
    }
    return 0.0f;
}

bool fill_escape_cpu_mpfr(const RenderRequest& request,
                          std::vector<float>& values) {
    const mpfr_prec_t precision = precision_bits(request.precision);
    MpfrRect rect(precision);
    if (!load_mpfr_rect(request, rect)) {
        return false;
    }
    mpfr_div_2ui(rect.half_pixel_width.get(), rect.pixel_width.get(), 1,
                 MPFR_RNDN);
    mpfr_div_2ui(rect.half_pixel_height.get(), rect.pixel_height.get(), 1,
                 MPFR_RNDN);

    const int width = request.width;
    const int height = request.height;
    const int max_iterations = request.max_iterations;
    values.assign(static_cast<std::size_t>(width) *
                      static_cast<std::size_t>(height),
                  0.0f);

    parallel_for_rows(height, [&](int y) {
        MpfrWorkspace workspace(precision);
        mpfr_mul_ui(workspace.c_im.get(), rect.pixel_height.get(),
                    static_cast<unsigned long>(y), MPFR_RNDN);
        mpfr_sub(workspace.c_im.get(), rect.top.get(),
                 workspace.c_im.get(), MPFR_RNDN);
        mpfr_sub(workspace.c_im.get(), workspace.c_im.get(),
                 rect.half_pixel_height.get(), MPFR_RNDN);

        const std::size_t row =
            static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
        for (int x = 0; x < width; ++x) {
            mpfr_mul_ui(workspace.c_re.get(), rect.pixel_width.get(),
                        static_cast<unsigned long>(x), MPFR_RNDN);
            mpfr_add(workspace.c_re.get(), rect.left.get(),
                     workspace.c_re.get(), MPFR_RNDN);
            mpfr_add(workspace.c_re.get(), workspace.c_re.get(),
                     rect.half_pixel_width.get(), MPFR_RNDN);
            values[row + static_cast<std::size_t>(x)] =
                escape_value_mpfr(workspace, max_iterations);
        }
    });
    return true;
}

bool fill_escape_cpu(const RenderRequest& request,
                     std::vector<float>& values) {
    switch (request.precision) {
    case Precision::Float:
        return fill_escape_cpu_native<float>(request, values);
    case Precision::Double:
        return fill_escape_cpu_native<double>(request, values);
    case Precision::Bits256:
    case Precision::Bits512:
    case Precision::Bits1024:
        return fill_escape_cpu_mpfr(request, values);
    }
    return false;
}

// Convert one MPFR value to a signed two's-complement fixed-point limb array.
bool export_fixed_point(mpfr_srcptr value, int bits, std::uint32_t* out) {
    const int limbs = bits / 32;
    const int fractional_bits = bits - kFixedIntegerBits;
    for (int i = 0; i < kFixedMaxLimbs; ++i) {
        out[i] = 0;
    }

    mpfr_t scaled;
    mpfr_init2(scaled, static_cast<mpfr_prec_t>(bits + 64));
    mpfr_set(scaled, value, MPFR_RNDN);
    mpfr_mul_2si(scaled, scaled, fractional_bits, MPFR_RNDN);

    mpz_t integer;
    mpz_init(integer);
    mpfr_get_z(integer, scaled, MPFR_RNDN);

    // Clamp to the representable Q(bits - kFixedIntegerBits) range.
    mpz_t upper;
    mpz_t lower;
    mpz_init(upper);
    mpz_setbit(upper, static_cast<mp_bitcnt_t>(bits - 1));
    mpz_sub_ui(upper, upper, 1);
    mpz_init(lower);
    mpz_setbit(lower, static_cast<mp_bitcnt_t>(bits - 1));
    mpz_neg(lower, lower);
    if (mpz_cmp(integer, upper) > 0) {
        mpz_set(integer, upper);
    } else if (mpz_cmp(integer, lower) < 0) {
        mpz_set(integer, lower);
    }

    const bool negative = mpz_sgn(integer) < 0;
    mpz_t magnitude;
    mpz_init(magnitude);
    if (negative) {
        mpz_neg(magnitude, integer);
    } else {
        mpz_set(magnitude, integer);
    }

    std::uint32_t temporary[kFixedMaxLimbs] = {};
    if (mpz_sgn(magnitude) != 0) {
        std::size_t count = 0;
        mpz_export(temporary, &count, -1, sizeof(std::uint32_t), 0, 0,
                   magnitude);
    }
    for (int i = 0; i < limbs; ++i) {
        out[i] = temporary[i];
    }
    if (negative) {
        std::uint64_t carry = 1;
        for (int i = 0; i < limbs; ++i) {
            const std::uint64_t sum =
                static_cast<std::uint64_t>(~out[i]) + carry;
            out[i] = static_cast<std::uint32_t>(sum);
            carry = sum >> 32;
        }
    }

    mpz_clear(magnitude);
    mpz_clear(lower);
    mpz_clear(upper);
    mpz_clear(integer);
    mpfr_clear(scaled);
    return true;
}

} // namespace

int iterations_for_scale(double scale) {
    if (!(scale > 0.0) || !std::isfinite(scale)) {
        return kAutoMinIterations;
    }
    const double zoom = std::max(1.0, scale / kAutoIterationScale);
    const double iterations =
        static_cast<double>(kAutoMinIterations) +
        kAutoIterationsPerZoom * std::log2(zoom);
    if (!std::isfinite(iterations)) {
        return kAutoMaxIterations;
    }
    return std::clamp(static_cast<int>(std::lround(iterations)),
                      kAutoMinIterations, kAutoMaxIterations);
}

const char* precision_name(Precision precision) {
    switch (precision) {
    case Precision::Float:
        return "float";
    case Precision::Double:
        return "double";
    case Precision::Bits256:
        return "256";
    case Precision::Bits512:
        return "512";
    case Precision::Bits1024:
        return "1024";
    }
    return "double";
}

int precision_bits(Precision precision) {
    switch (precision) {
    case Precision::Float:
        return 32;
    case Precision::Double:
        return 64;
    case Precision::Bits256:
        return 256;
    case Precision::Bits512:
        return 512;
    case Precision::Bits1024:
        return 1024;
    }
    return 64;
}

bool precision_is_arbitrary(Precision precision) {
    return precision_bits(precision) > 64;
}

Precision next_precision(Precision precision) {
    switch (precision) {
    case Precision::Float:
        return Precision::Double;
    case Precision::Double:
        return Precision::Bits256;
    case Precision::Bits256:
        return Precision::Bits512;
    case Precision::Bits512:
        return Precision::Bits1024;
    case Precision::Bits1024:
        return Precision::Float;
    }
    return Precision::Double;
}

Precision previous_precision(Precision precision) {
    switch (precision) {
    case Precision::Float:
        return Precision::Bits1024;
    case Precision::Double:
        return Precision::Float;
    case Precision::Bits256:
        return Precision::Double;
    case Precision::Bits512:
        return Precision::Bits256;
    case Precision::Bits1024:
        return Precision::Bits512;
    }
    return Precision::Double;
}

bool build_fixed_point_rect(const RenderRequest& request,
                            FixedPointRect& rect) {
    rect = FixedPointRect{};
    if (!precision_is_arbitrary(request.precision)) {
        return false;
    }
    const int bits = precision_bits(request.precision);
    MpfrRect coordinates(static_cast<mpfr_prec_t>(bits));
    if (!load_mpfr_rect(request, coordinates)) {
        return false;
    }
    rect.bits = bits;
    return export_fixed_point(coordinates.left.get(), bits, rect.left) &&
           export_fixed_point(coordinates.top.get(), bits, rect.top) &&
           export_fixed_point(coordinates.pixel_width.get(), bits,
                              rect.pixel_width) &&
           export_fixed_point(coordinates.pixel_height.get(), bits,
                              rect.pixel_height);
}

EscapeField compute_escape_cpu(const RenderRequest& request) {
    EscapeField field;
    if (!valid_request(request)) {
        return field;
    }

    field.width = request.width;
    field.height = request.height;
    if (!fill_escape_cpu(request, field.values)) {
        return EscapeField{};
    }
    summarize(field);
    return field;
}

EscapeField compute_escape(const RenderRequest& request) {
    EscapeField field;
    if (!valid_request(request)) {
        return field;
    }

    field.width = request.width;
    field.height = request.height;

#ifdef MANDEL_RAY_WITH_CUDA
    if (cuda_available()) {
        std::string error;
        if (compute_escape_cuda(request, field.values, error)) {
            field.used_cuda = true;
        } else {
            field.values.clear();
        }
    }
#endif

    if (!field.used_cuda) {
        if (!fill_escape_cpu(request, field.values)) {
            return EscapeField{};
        }
    }
    summarize(field);
    return field;
}

std::vector<unsigned char> grayscale(const EscapeField& field) {
    std::vector<unsigned char> pixels(field.values.size(), 0);
    if (field.values.empty()) {
        return pixels;
    }
    if (field.escaped_pixels == 0) {
        return pixels;
    }

    const double minimum = static_cast<double>(field.min_escape);
    const double maximum = static_cast<double>(field.max_escape);
    const double log_minimum = std::log(minimum);
    const double log_range = std::log(maximum) - log_minimum;

    for (std::size_t i = 0; i < field.values.size(); ++i) {
        const double value = static_cast<double>(field.values[i]);
        if (!(value > 0.0)) {
            pixels[i] = 0;
            continue;
        }
        if (!(log_range > 0.0)) {
            // There is no visible range to spread out.  Keeping an escaped
            // pixel white distinguishes it from the black interior.
            pixels[i] = 255;
            continue;
        }
        // Compress high escape depths logarithmically.  A single pixel very
        // close to the set can have an escape depth orders of magnitude larger
        // than the rest of the view; a linear scale would leave nearly the
        // whole exterior black.  The endpoints still span black to white.
        double normalized = (std::log(value) - log_minimum) / log_range;
        normalized = std::clamp(normalized, 0.0, 1.0);
        pixels[i] = static_cast<unsigned char>(
            std::lround(normalized * 255.0));
    }
    return pixels;
}

std::vector<unsigned char> equalized_grayscale(const EscapeField& field) {
    std::vector<unsigned char> pixels(field.values.size(), 0);
    if (field.values.empty()) {
        return pixels;
    }

    std::vector<float> escaped;
    escaped.reserve(static_cast<std::size_t>(field.escaped_pixels));
    for (float value : field.values) {
        if (value > 0.0f) {
            escaped.push_back(value);
        }
    }
    if (escaped.empty()) {
        return pixels;
    }
    std::sort(escaped.begin(), escaped.end());

    // A single distinct escape depth gives no distribution to equalize.
    if (!(escaped.front() < escaped.back())) {
        for (std::size_t i = 0; i < field.values.size(); ++i) {
            if (field.values[i] > 0.0f) {
                pixels[i] = 255;
            }
        }
        return pixels;
    }

    const double last_rank =
        static_cast<double>(escaped.size() - 1);
    for (std::size_t i = 0; i < field.values.size(); ++i) {
        const float value = field.values[i];
        if (!(value > 0.0f)) {
            pixels[i] = 0;
            continue;
        }
        // Average the ranks of equal values so that duplicates map to the
        // same gray level and the mapping stays monotone.
        const auto range =
            std::equal_range(escaped.begin(), escaped.end(), value);
        const std::size_t first =
            static_cast<std::size_t>(range.first - escaped.begin());
        const std::size_t last =
            static_cast<std::size_t>(range.second - escaped.begin());
        const double rank =
            (static_cast<double>(first) +
             static_cast<double>(last) - 1.0) *
            0.5;
        const double normalized =
            std::clamp(rank / last_rank, 0.0, 1.0);
        pixels[i] = static_cast<unsigned char>(
            std::lround(normalized * 255.0));
    }
    return pixels;
}

} // namespace mandelbrot
