#ifndef MANDEL_RAY_MANDELBROT_RENDER_H
#define MANDEL_RAY_MANDELBROT_RENDER_H

#include <cstddef>
#include <string>
#include <vector>

namespace mandelbrot {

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

// CUDA backend entry points.  These are only linked when the viewer is built
// with CUDA support.
bool cuda_available();
bool compute_escape_cuda(const RenderRequest& request,
                         std::vector<float>& values, std::string& error);

} // namespace mandelbrot

#endif
