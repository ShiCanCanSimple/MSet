#ifndef MANDEL_RAY_MANDELBROT_RENDER_H
#define MANDEL_RAY_MANDELBROT_RENDER_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mandelbrot {

// Calculation precision of the escape-time iteration.
//
// Float and Double use the corresponding native CPU/GPU type.  Bits256,
// Bits512 and Bits1024 are arbitrary-precision levels.  On the CPU they are
// implemented with MPFR; on CUDA they are implemented with a signed
// fixed-point representation (see FixedPointRect below).
enum class Precision : int {
    Float = 0,
    Double = 1,
    Bits256 = 2,
    Bits512 = 3,
    Bits1024 = 4,
};

// Short user-facing name: "float", "double", "256", "512" or "1024".
const char* precision_name(Precision precision);

// Number of significand bits: 32, 64, or the arbitrary-precision level.
int precision_bits(Precision precision);

// True for the MPFR/fixed-point arbitrary-precision levels.
bool precision_is_arbitrary(Precision precision);

// Cycle through the available precisions.
Precision next_precision(Precision precision);
Precision previous_precision(Precision precision);

// Automatic escape-iteration limit for a view whose scale is `scale` pixels
// per complex-plane unit.  This is the log-zoom formula used by the trajectory
// viewer: it grows from 256 up to a cap of 4096 as the view is zoomed in.
int iterations_for_scale(double scale);

// A rectangular, equally spaced sample grid covering part of the complex plane.
// (left, top) is the upper-left corner of the whole image; each pixel is
// sampled at its center, so pixel (x, y) uses
//   re = left + (x + 0.5) * pixel_width
//   im = top  - (y + 0.5) * pixel_height
// and the image extends to (left + width * pixel_width,
// top - height * pixel_height).  im increases upwards.
struct RenderRequest {
    int width = 0;
    int height = 0;
    double left = 0.0;
    double top = 0.0;
    double pixel_width = 1.0;
    double pixel_height = 1.0;
    int max_iterations = 256;
    Precision precision = Precision::Double;

    // Optional full-precision decimal coordinates (absolute coordinates).
    // They are only consulted for the arbitrary-precision modes.  When a
    // string is empty the corresponding double field is used instead.  The
    // viewer fills these with MPFR values derived from the full-precision
    // origin and the current relative view, which is what makes deep zooms
    // meaningful even though the view itself is stored in double.
    std::string left_text;
    std::string top_text;
    std::string pixel_width_text;
    std::string pixel_height_text;
};

// Escape-time field.  values contains one entry per pixel: exactly 0 for a
// point that did not escape within max_iterations (Mandelbrot set interior),
// or the continuous escape depth for a point that escaped.
struct EscapeField {
    int width = 0;
    int height = 0;
    std::vector<float> values;
    float min_escape = 0.0f;
    float max_escape = 0.0f;
    std::size_t escaped_pixels = 0;
    bool used_cuda = false;
};

// Compute the escape field, using CUDA when this build has it and a usable
// device exists, and otherwise using a multi-threaded CPU implementation.
EscapeField compute_escape(const RenderRequest& request);

// Direct CPU implementation, also useful for callers that want to force it.
EscapeField compute_escape_cpu(const RenderRequest& request);

// Map the escape depths of the pixels that escaped to gray levels.  The
// smallest escape depth in the field becomes black (0), and the largest becomes
// white (255), with logarithmic compression between them.  Interior pixels are
// always black.  If the visible field has no escaped pixels every pixel is
// black; if all escaped pixels have the same depth they are white.
std::vector<unsigned char> grayscale(const EscapeField& field);

// Animation-friendly grayscale mapping based on the rank (percentile) of each
// escaped pixel's continuous escape depth within the same frame.  Interior
// pixels stay black and escaped pixels use the full 0..255 range, so deep zooms
// keep a broad gradient instead of collapsing towards black when a few pixels
// have exceptionally large escape depths.  The mapping is monotone in the
// escape depth and uses the whole distribution rather than just its minimum
// and maximum, which also avoids abrupt brightness changes caused by a single
// extreme pixel entering or leaving the frame.
std::vector<unsigned char> equalized_grayscale(const EscapeField& field);

// Fixed-point input rectangle used by the CUDA arbitrary-precision kernels.
//
// Every coordinate is a signed two's-complement number with `bits` bits:
// kFixedIntegerBits integer bits (including the sign) and the remaining bits
// are fractional, so the value v is stored as round(v * 2^(bits - 16)).
// Limbs are little-endian 32-bit words.  This declaration is shared with the
// host-side conversion in mandelbrot_render.cpp; the CUDA kernel reads the
// first bits/32 limbs of each array.
constexpr int kFixedIntegerBits = 16;
constexpr int kFixedMaxLimbs = 1024 / 32;

struct FixedPointRect {
    int bits = 0;
    std::uint32_t left[kFixedMaxLimbs] = {};
    std::uint32_t top[kFixedMaxLimbs] = {};
    std::uint32_t pixel_width[kFixedMaxLimbs] = {};
    std::uint32_t pixel_height[kFixedMaxLimbs] = {};
};

// Convert the request's rectangle to fixed point for the selected
// arbitrary-precision level.  Returns false for non-arbitrary precisions or
// when a coordinate string cannot be parsed.
bool build_fixed_point_rect(const RenderRequest& request,
                            FixedPointRect& rect);

// CUDA backend entry points.  These are only linked when the viewer is built
// with CUDA support.
bool cuda_available();
bool compute_escape_cuda(const RenderRequest& request,
                         std::vector<float>& values, std::string& error);

} // namespace mandelbrot

#endif
