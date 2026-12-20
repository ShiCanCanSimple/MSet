#include "mandelbrot_render.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <thread>
#include <utility>

namespace mandelbrot {
namespace {

float escape_value(double c_re, double c_im, int max_iterations) {
    double z_re = 0.0;
    double z_im = 0.0;
    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        const double next_re =
            z_re * z_re - z_im * z_im + c_re;
        const double next_im = 2.0 * z_re * z_im + c_im;
        z_re = next_re;
        z_im = next_im;

        const double radius_squared = z_re * z_re + z_im * z_im;
        if (!(radius_squared <= 4.0)) {
            // Continuous iteration count.  It removes most of the visible
            // banding that a raw integer count would produce.
            if (std::isfinite(radius_squared) && radius_squared > 0.0) {
                const double log_abs = 0.5 * std::log(radius_squared);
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

void fill_escape_cpu(const RenderRequest& request,
                     std::vector<float>& values) {
    const int width = request.width;
    const int height = request.height;
    const int max_iterations = request.max_iterations;
    values.assign(static_cast<std::size_t>(width) *
                      static_cast<std::size_t>(height),
                  0.0f);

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
            const double c_im =
                request.top -
                (static_cast<double>(y) + 0.5) * request.pixel_height;
            const std::size_t row =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
            for (int x = 0; x < width; ++x) {
                const double c_re =
                    request.left +
                    (static_cast<double>(x) + 0.5) * request.pixel_width;
                values[row + static_cast<std::size_t>(x)] =
                    escape_value(c_re, c_im, max_iterations);
            }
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

} // namespace

EscapeField compute_escape_cpu(const RenderRequest& request) {
    EscapeField field;
    if (!valid_request(request)) {
        return field;
    }

    field.width = request.width;
    field.height = request.height;
    fill_escape_cpu(request, field.values);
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
        fill_escape_cpu(request, field.values);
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

} // namespace mandelbrot
