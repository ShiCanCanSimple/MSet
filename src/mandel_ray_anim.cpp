// mandel-ray-anim: render a Mandelbrot-set animation from a list of keyframes.
//
// Every frame is rendered with the same renderer the trajectory viewer uses
// (mandelbrot_render.h) and written to a PNG file.  When all frames have been
// rendered, ffmpeg is asked to assemble them into an animated GIF or an MP4.

#include "mandelbrot_render.h"
#include "mandel_ray_trajectory.h"

#include <mpfr.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;

using namespace mandel_trajectory;

// The viewer stores its view in MPFR at this precision; the largest render
// precision (1024 bits) needs much less.  Keeping the same value lets the
// animation reproduce the viewer's deep zooms.
constexpr mpfr_prec_t kCoordinatePrecisionBits = 1280;

// At zoom 1 the shorter image side spans six complex-plane units.  This is
// exactly the viewer's initial view (half extent 3), so a keyframe zoom of 1
// shows [-3, 3] on the shorter side regardless of the image aspect ratio.
constexpr double kBaseViewSpan = 6.0;

struct BigFloat {
    explicit BigFloat(mpfr_prec_t precision) {
        mpfr_init2(value_, precision);
    }

    ~BigFloat() {
        mpfr_clear(value_);
    }

    BigFloat(const BigFloat& other) {
        mpfr_init2(value_, mpfr_get_prec(other.value_));
        mpfr_set(value_, other.value_, MPFR_RNDN);
    }

    BigFloat(BigFloat&& other) noexcept {
        mpfr_init2(value_, 2);
        mpfr_swap(value_, other.value_);
    }

    BigFloat& operator=(const BigFloat& other) {
        if (this != &other) {
            if (mpfr_get_prec(value_) != mpfr_get_prec(other.value_)) {
                mpfr_set_prec(value_, mpfr_get_prec(other.value_));
            }
            mpfr_set(value_, other.value_, MPFR_RNDN);
        }
        return *this;
    }

    BigFloat& operator=(BigFloat&& other) noexcept {
        if (this != &other) {
            mpfr_swap(value_, other.value_);
        }
        return *this;
    }

    mpfr_ptr get() {
        return value_;
    }

    mpfr_srcptr get() const {
        return value_;
    }

private:
    mpfr_t value_;
};

// Same decimal export as the viewer uses when it hands full-precision
// coordinates to the renderer.
std::string format_mpfr_decimal(mpfr_srcptr value) {
    if (mpfr_zero_p(value)) {
        return "0";
    }
    const bool negative = mpfr_signbit(value) != 0;
    mpfr_exp_t exponent = 0;
    char* raw = mpfr_get_str(nullptr, &exponent, 10, 0, value, MPFR_RNDN);
    if (raw == nullptr) {
        return {};
    }
    std::string digits(raw);
    mpfr_free_str(raw);
    if (!digits.empty() && (digits[0] == '-' || digits[0] == '+')) {
        digits.erase(0, 1);
    }
    if (digits.empty()) {
        return "0";
    }

    std::string result;
    if (negative) {
        result.push_back('-');
    }
    if (exponent <= 0) {
        result += "0.";
        result.append(static_cast<std::size_t>(-exponent), '0');
        result += digits;
    } else if (exponent < static_cast<mpfr_exp_t>(digits.size())) {
        result.append(digits, 0, static_cast<std::size_t>(exponent));
        result.push_back('.');
        result.append(digits, static_cast<std::size_t>(exponent),
                      std::string::npos);
    } else {
        result += digits;
        result.append(
            static_cast<std::size_t>(exponent -
                                     static_cast<mpfr_exp_t>(digits.size())),
            '0');
    }
    return result;
}

bool is_decimal_token(const std::string& text) {
    std::size_t i = 0;
    if (i < text.size() && (text[i] == '+' || text[i] == '-')) {
        ++i;
    }
    bool digits = false;
    while (i < text.size() &&
           std::isdigit(static_cast<unsigned char>(text[i]))) {
        ++i;
        digits = true;
    }
    if (i < text.size() && text[i] == '.') {
        ++i;
        while (i < text.size() &&
               std::isdigit(static_cast<unsigned char>(text[i]))) {
            ++i;
            digits = true;
        }
    }
    if (!digits) {
        return false;
    }
    if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
        ++i;
        if (i < text.size() && (text[i] == '+' || text[i] == '-')) {
            ++i;
        }
        bool exponent_digits = false;
        while (i < text.size() &&
               std::isdigit(static_cast<unsigned char>(text[i]))) {
            ++i;
            exponent_digits = true;
        }
        if (!exponent_digits) {
            return false;
        }
    }
    return i == text.size();
}

bool parse_double_strict(const std::string& text, double& value) {
    if (text.empty()) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const double result = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || errno == ERANGE ||
        !std::isfinite(result)) {
        return false;
    }
    value = result;
    return true;
}

std::string lowercase(std::string text) {
    for (char& c : text) {
        c = static_cast<char>(
            std::tolower(static_cast<unsigned char>(c)));
    }
    return text;
}

std::string format_number(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.15g", value);
    return buffer;
}

// ---------------------------------------------------------------------------
// Keyframes and interpolation

struct Keyframe {
    Keyframe(mpfr_prec_t precision, double time_value,
             const std::string& x_text, const std::string& y_text,
             const std::string& zoom_text)
        : time(time_value),
          x(precision),
          y(precision),
          zoom(precision),
          log_zoom(precision),
          dx(precision),
          dy(precision),
          dlog_zoom(precision),
          w(precision),
          dx_w(precision),
          dy_w(precision) {
        if (mpfr_set_str(x.get(), x_text.c_str(), 10, MPFR_RNDN) != 0 ||
            mpfr_set_str(y.get(), y_text.c_str(), 10, MPFR_RNDN) != 0 ||
            mpfr_set_str(zoom.get(), zoom_text.c_str(), 10, MPFR_RNDN) != 0) {
            throw std::runtime_error("invalid keyframe number");
        }
        if (!mpfr_number_p(x.get()) || !mpfr_number_p(y.get()) ||
            !mpfr_number_p(zoom.get()) || mpfr_sgn(zoom.get()) <= 0) {
            throw std::runtime_error("keyframe numbers must be finite and "
                                     "zoom must be positive");
        }
        mpfr_log(log_zoom.get(), zoom.get(), MPFR_RNDN);
    }

    double time = 0.0;
    BigFloat x;
    BigFloat y;
    BigFloat zoom;
    BigFloat log_zoom;
    // Derivatives with respect to time, used by the cubic spline.
    BigFloat dx;
    BigFloat dy;
    BigFloat dlog_zoom;
    // Zoom-compensated timing coordinate and the center derivatives with
    // respect to it, used by PanTiming::Screen.
    BigFloat w;
    BigFloat dx_w;
    BigFloat dy_w;
};

enum class Interpolation {
    Linear,
    Spline,
};

enum class PanTiming {
    // Interpolate the center directly against time.
    Time,
    // Interpolate the center in a zoom-compensated parameter whose
    // derivative is roughly 1/zoom, so the apparent pan speed on screen is
    // even while the zoom factor changes.
    Screen,
};

void set_slope(BigFloat& out, const BigFloat& earlier,
               const BigFloat& later, double dt) {
    if (!(dt > 0.0)) {
        throw std::runtime_error("keyframe times must be strictly increasing");
    }
    BigFloat delta(mpfr_get_prec(out.get()));
    mpfr_sub(delta.get(), later.get(), earlier.get(), MPFR_RNDN);
    mpfr_set_d(out.get(), dt, MPFR_RNDN);
    mpfr_div(out.get(), delta.get(), out.get(), MPFR_RNDN);
}

void set_slope_big(BigFloat& out, const BigFloat& earlier,
                   const BigFloat& later, const BigFloat& dt) {
    if (mpfr_sgn(dt.get()) <= 0) {
        throw std::runtime_error("keyframe times must be strictly increasing");
    }
    BigFloat delta(mpfr_get_prec(out.get()));
    mpfr_sub(delta.get(), later.get(), earlier.get(), MPFR_RNDN);
    mpfr_div(out.get(), delta.get(), dt.get(), MPFR_RNDN);
}

// Integral of 1/zoom over one keyframe interval when log(zoom) is linear
// in time.  This is the spacing of the zoom-compensated timing coordinate:
//   dt * (1/z_i) * (1 - exp(-lr)) / lr,  lr = log(z_{i+1}) - log(z_i).
void screen_w_interval(BigFloat& out, const Keyframe& a,
                       const Keyframe& b) {
    const mpfr_prec_t precision = mpfr_get_prec(out.get());
    BigFloat log_ratio(precision);
    mpfr_sub(log_ratio.get(), b.log_zoom.get(), a.log_zoom.get(),
             MPFR_RNDN);
    BigFloat factor(precision);
    if (mpfr_zero_p(log_ratio.get())) {
        mpfr_set_ui(factor.get(), 1, MPFR_RNDN);
    } else {
        BigFloat negative_ratio(precision);
        mpfr_neg(negative_ratio.get(), log_ratio.get(), MPFR_RNDN);
        // -(exp(-lr) - 1) = 1 - exp(-lr); expm1 keeps small ratios accurate.
        mpfr_expm1(factor.get(), negative_ratio.get(), MPFR_RNDN);
        mpfr_neg(factor.get(), factor.get(), MPFR_RNDN);
        mpfr_div(factor.get(), factor.get(), log_ratio.get(), MPFR_RNDN);
    }
    BigFloat inv_zoom(precision);
    mpfr_ui_div(inv_zoom.get(), 1, a.zoom.get(), MPFR_RNDN);
    mpfr_mul(factor.get(), factor.get(), inv_zoom.get(), MPFR_RNDN);
    mpfr_mul_d(factor.get(), factor.get(), b.time - a.time, MPFR_RNDN);
    mpfr_set(out.get(), factor.get(), MPFR_RNDN);
}

// Fraction of the zoom-compensated integral completed at parameter s in
// [0, 1] for the interval a -> b, where log(zoom) is linear in s.
void screen_progress(BigFloat& out, const Keyframe& a, const Keyframe& b,
                     const BigFloat& s) {
    const mpfr_prec_t precision = mpfr_get_prec(out.get());
    BigFloat log_ratio(precision);
    mpfr_sub(log_ratio.get(), b.log_zoom.get(), a.log_zoom.get(),
             MPFR_RNDN);
    if (mpfr_zero_p(log_ratio.get())) {
        mpfr_set(out.get(), s.get(), MPFR_RNDN);
        return;
    }
    BigFloat negative_ratio(precision);
    mpfr_neg(negative_ratio.get(), log_ratio.get(), MPFR_RNDN);
    BigFloat numerator(precision);
    BigFloat denominator(precision);
    BigFloat scaled(precision);
    mpfr_mul(scaled.get(), negative_ratio.get(), s.get(), MPFR_RNDN);
    mpfr_expm1(numerator.get(), scaled.get(), MPFR_RNDN);
    mpfr_expm1(denominator.get(), negative_ratio.get(), MPFR_RNDN);
    mpfr_div(out.get(), numerator.get(), denominator.get(), MPFR_RNDN);
}

// Catmull-Rom style tangents on a possibly non-uniform time grid.  The
// endpoints use the slope of their single adjacent interval.
void build_tangents(std::vector<Keyframe>& keys, PanTiming pan_timing) {
    const std::size_t n = keys.size();
    if (n <= 1) {
        for (Keyframe& key : keys) {
            mpfr_set_zero(key.dx.get(), 0);
            mpfr_set_zero(key.dy.get(), 0);
            mpfr_set_zero(key.dlog_zoom.get(), 0);
            mpfr_set_zero(key.w.get(), 0);
            mpfr_set_zero(key.dx_w.get(), 0);
            mpfr_set_zero(key.dy_w.get(), 0);
        }
        return;
    }

    const double first_dt = keys[1].time - keys[0].time;
    set_slope(keys[0].dx, keys[0].x, keys[1].x, first_dt);
    set_slope(keys[0].dy, keys[0].y, keys[1].y, first_dt);
    set_slope(keys[0].dlog_zoom, keys[0].log_zoom, keys[1].log_zoom,
              first_dt);

    for (std::size_t i = 1; i + 1 < n; ++i) {
        const double dt = keys[i + 1].time - keys[i - 1].time;
        set_slope(keys[i].dx, keys[i - 1].x, keys[i + 1].x, dt);
        set_slope(keys[i].dy, keys[i - 1].y, keys[i + 1].y, dt);
        set_slope(keys[i].dlog_zoom, keys[i - 1].log_zoom,
                  keys[i + 1].log_zoom, dt);
    }

    const std::size_t last = n - 1;
    const double last_dt = keys[last].time - keys[last - 1].time;
    set_slope(keys[last].dx, keys[last - 1].x, keys[last].x, last_dt);
    set_slope(keys[last].dy, keys[last - 1].y, keys[last].y, last_dt);
    set_slope(keys[last].dlog_zoom, keys[last - 1].log_zoom,
              keys[last].log_zoom, last_dt);

    if (pan_timing != PanTiming::Screen) {
        return;
    }

    mpfr_set_zero(keys[0].w.get(), 0);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        BigFloat interval(mpfr_get_prec(keys[i].w.get()));
        screen_w_interval(interval, keys[i], keys[i + 1]);
        mpfr_add(keys[i + 1].w.get(), keys[i].w.get(), interval.get(),
                 MPFR_RNDN);
    }

    BigFloat first_w(mpfr_get_prec(keys[0].w.get()));
    mpfr_sub(first_w.get(), keys[1].w.get(), keys[0].w.get(), MPFR_RNDN);
    set_slope_big(keys[0].dx_w, keys[0].x, keys[1].x, first_w);
    set_slope_big(keys[0].dy_w, keys[0].y, keys[1].y, first_w);

    for (std::size_t i = 1; i + 1 < n; ++i) {
        BigFloat span(mpfr_get_prec(keys[0].w.get()));
        mpfr_sub(span.get(), keys[i + 1].w.get(), keys[i - 1].w.get(),
                 MPFR_RNDN);
        set_slope_big(keys[i].dx_w, keys[i - 1].x, keys[i + 1].x, span);
        set_slope_big(keys[i].dy_w, keys[i - 1].y, keys[i + 1].y, span);
    }

    BigFloat last_w(mpfr_get_prec(keys[0].w.get()));
    mpfr_sub(last_w.get(), keys[last].w.get(), keys[last - 1].w.get(),
             MPFR_RNDN);
    set_slope_big(keys[last].dx_w, keys[last - 1].x, keys[last].x, last_w);
    set_slope_big(keys[last].dy_w, keys[last - 1].y, keys[last].y, last_w);
}

void hermite_component(BigFloat& out, const BigFloat& p0,
                       const BigFloat& m0, const BigFloat& p1,
                       const BigFloat& m1, const BigFloat& dt,
                       const BigFloat& s) {
    const mpfr_prec_t precision = mpfr_get_prec(out.get());
    BigFloat s2(precision);
    BigFloat s3(precision);
    BigFloat h00(precision);
    BigFloat h10(precision);
    BigFloat h01(precision);
    BigFloat h11(precision);
    BigFloat term(precision);

    mpfr_mul(s2.get(), s.get(), s.get(), MPFR_RNDN);
    mpfr_mul(s3.get(), s2.get(), s.get(), MPFR_RNDN);

    // h00 = 2 s^3 - 3 s^2 + 1
    mpfr_mul_ui(h00.get(), s3.get(), 2, MPFR_RNDN);
    mpfr_mul_ui(term.get(), s2.get(), 3, MPFR_RNDN);
    mpfr_sub(h00.get(), h00.get(), term.get(), MPFR_RNDN);
    mpfr_add_ui(h00.get(), h00.get(), 1, MPFR_RNDN);

    // h10 = s^3 - 2 s^2 + s
    mpfr_set(h10.get(), s3.get(), MPFR_RNDN);
    mpfr_mul_ui(term.get(), s2.get(), 2, MPFR_RNDN);
    mpfr_sub(h10.get(), h10.get(), term.get(), MPFR_RNDN);
    mpfr_add(h10.get(), h10.get(), s.get(), MPFR_RNDN);

    // h01 = -2 s^3 + 3 s^2
    mpfr_mul_ui(h01.get(), s3.get(), 2, MPFR_RNDN);
    mpfr_neg(h01.get(), h01.get(), MPFR_RNDN);
    mpfr_mul_ui(term.get(), s2.get(), 3, MPFR_RNDN);
    mpfr_add(h01.get(), h01.get(), term.get(), MPFR_RNDN);

    // h11 = s^3 - s^2
    mpfr_sub(h11.get(), s3.get(), s2.get(), MPFR_RNDN);

    mpfr_mul(out.get(), h00.get(), p0.get(), MPFR_RNDN);
    mpfr_mul(term.get(), h10.get(), m0.get(), MPFR_RNDN);
    mpfr_mul(term.get(), term.get(), dt.get(), MPFR_RNDN);
    mpfr_add(out.get(), out.get(), term.get(), MPFR_RNDN);
    mpfr_mul(term.get(), h01.get(), p1.get(), MPFR_RNDN);
    mpfr_add(out.get(), out.get(), term.get(), MPFR_RNDN);
    mpfr_mul(term.get(), h11.get(), m1.get(), MPFR_RNDN);
    mpfr_mul(term.get(), term.get(), dt.get(), MPFR_RNDN);
    mpfr_add(out.get(), out.get(), term.get(), MPFR_RNDN);
}

void sample_keyframes(const std::vector<Keyframe>& keys, double time,
                      Interpolation interpolation, PanTiming pan_timing,
                      BigFloat& x, BigFloat& y, BigFloat& zoom) {
    if (keys.empty()) {
        throw std::runtime_error("no keyframes");
    }
    if (time <= keys.front().time) {
        mpfr_set(x.get(), keys.front().x.get(), MPFR_RNDN);
        mpfr_set(y.get(), keys.front().y.get(), MPFR_RNDN);
        mpfr_set(zoom.get(), keys.front().zoom.get(), MPFR_RNDN);
        return;
    }
    if (time >= keys.back().time) {
        mpfr_set(x.get(), keys.back().x.get(), MPFR_RNDN);
        mpfr_set(y.get(), keys.back().y.get(), MPFR_RNDN);
        mpfr_set(zoom.get(), keys.back().zoom.get(), MPFR_RNDN);
        return;
    }

    std::size_t lo = 0;
    std::size_t hi = keys.size() - 1;
    while (lo + 1 < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (time < keys[mid].time) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    const std::size_t i = lo;
    const double dt = keys[i + 1].time - keys[i].time;
    const double s_value = (time - keys[i].time) / dt;
    const mpfr_prec_t precision = mpfr_get_prec(x.get());
    BigFloat s(precision);
    mpfr_set_d(s.get(), s_value, MPFR_RNDN);
    BigFloat time_interval(precision);
    mpfr_set_d(time_interval.get(), dt, MPFR_RNDN);
    BigFloat progress(precision);
    if (pan_timing == PanTiming::Screen) {
        screen_progress(progress, keys[i], keys[i + 1], s);
    } else {
        mpfr_set(progress.get(), s.get(), MPFR_RNDN);
    }

    BigFloat log_zoom(precision);
    if (interpolation == Interpolation::Linear) {
        BigFloat delta(precision);
        mpfr_sub(delta.get(), keys[i + 1].x.get(), keys[i].x.get(),
                 MPFR_RNDN);
        mpfr_mul(delta.get(), delta.get(), progress.get(), MPFR_RNDN);
        mpfr_add(x.get(), keys[i].x.get(), delta.get(), MPFR_RNDN);

        mpfr_sub(delta.get(), keys[i + 1].y.get(), keys[i].y.get(),
                 MPFR_RNDN);
        mpfr_mul(delta.get(), delta.get(), progress.get(), MPFR_RNDN);
        mpfr_add(y.get(), keys[i].y.get(), delta.get(), MPFR_RNDN);

        mpfr_sub(delta.get(), keys[i + 1].log_zoom.get(),
                 keys[i].log_zoom.get(), MPFR_RNDN);
        mpfr_mul(delta.get(), delta.get(), s.get(), MPFR_RNDN);
        mpfr_add(log_zoom.get(), keys[i].log_zoom.get(), delta.get(),
                 MPFR_RNDN);
    } else {
        if (pan_timing == PanTiming::Screen) {
            BigFloat w_interval(precision);
            mpfr_sub(w_interval.get(), keys[i + 1].w.get(),
                     keys[i].w.get(), MPFR_RNDN);
            hermite_component(x, keys[i].x, keys[i].dx_w, keys[i + 1].x,
                              keys[i + 1].dx_w, w_interval, progress);
            hermite_component(y, keys[i].y, keys[i].dy_w, keys[i + 1].y,
                              keys[i + 1].dy_w, w_interval, progress);
        } else {
            hermite_component(x, keys[i].x, keys[i].dx, keys[i + 1].x,
                              keys[i + 1].dx, time_interval, s);
            hermite_component(y, keys[i].y, keys[i].dy, keys[i + 1].y,
                              keys[i + 1].dy, time_interval, s);
        }
        hermite_component(log_zoom, keys[i].log_zoom,
                          keys[i].dlog_zoom, keys[i + 1].log_zoom,
                          keys[i + 1].dlog_zoom, time_interval, s);
    }
    // Zoom is interpolated in log space, so a linear (polyline) zoom is an
    // exponential zoom and every frame has a positive zoom factor.
    mpfr_exp(zoom.get(), log_zoom.get(), MPFR_RNDN);
}

// ---------------------------------------------------------------------------
// Command line

struct Options {
    std::string keyframe_file;
    std::vector<std::string> trajectory_inputs;
    bool draw_landing = true;
    std::string output_dir = "mandel-ray-anim-output";
    std::string name;
    int width = 640;
    int height = 360;
    double fps = 30.0;
    bool duration_set = false;
    double duration = 0.0;
    bool frames_set = false;
    long long frames = 0;
    Interpolation interpolation = Interpolation::Linear;
    PanTiming pan_timing = PanTiming::Screen;
    std::string tone = "equalize";
    std::string precision = "auto";
    int max_iterations = 0;
    std::string format = "mp4";
    int crf = 18;
    std::string preset = "medium";
    std::string ffmpeg = "ffmpeg";
    bool compose_only = false;
    bool clean_frames = false;
    bool quiet = false;
};

const char* kUsage = R"(Usage: mandel-ray-anim [options] <keyframes-file> [trajectory-or-dir ...]

Render a Mandelbrot-set animation from a keyframe sequence.  Frames are
written as PNG files and then assembled into an animated GIF or an MP4
video with ffmpeg.

Keyframe file
  Blank lines and text after '#' are ignored.  Commas and semicolons may be
  used as separators instead of spaces.  Each keyframe is one line:

      time  center_re  center_im  zoom

  time is in seconds; center_re, center_im and zoom are decimal numbers and
  may carry far more digits than double precision (they are kept in MPFR).
  Times must be non-negative and strictly increasing.  zoom > 0, where a
  zoom of 1 makes the shorter image side cover the complex range [-3, 3]
  (the viewer's initial view).  The animation lasts until the last keyframe
  unless --duration or --frames overrides it; before the first and after the
  last keyframe the first/last keyframe is held.

Trajectories
  Extra positional arguments and --trajectory options are external-ray
  trajectory CSV files or directories, accepted exactly like the trajectory
  viewer: directories are scanned for *.csv files (not recursive), files
  ending in _landpoin.csv or _landpoint.csv are landing-point files, and each
  trajectory automatically loads its sibling <name>_landpoin.csv (or
  <name>_landpoint.csv).  Landing-point files also load their matching
  trajectory CSV when it exists.  CSV headers need re/im columns (or x/y).
  Missing or invalid files produce warnings and are skipped; if trajectory
  inputs are given but none load, the program exits with an error.

  Trajectories are drawn over every frame in the viewer's palette, with a
  square at each start point and a filled circle at each end point.  Label
  markers for the landing points (x) are controlled by
  --landing-points / --no-landing-points (default: drawn when present).

Interpolation
  linear (or polyline): piecewise linear interpolation between keyframes.
  spline: C1 cubic Hermite spline (Catmull-Rom tangents, non-uniform times).
  center_re, center_im and log(zoom) are interpolated; interpolating zoom in
  log space makes a polyline zoom exponential in time.

  The center is moved in a zoom-compensated timing parameter by default
  (--pan-timing screen): its progress over a keyframe interval follows the
  integral of 1/zoom, so the apparent pan speed on screen stays even while
  the zoom factor changes rapidly.  Use --pan-timing time to interpolate the
  center directly in time instead (the old behavior).  Keyframe values and
  the zoom interpolation are identical in both modes.

Options
  -o, --output DIR        output directory (default: mandel-ray-anim-output)
      --name NAME         base name of the frame directory and output files
                          (default: keyframe file name without extension)
      --width N           frame width in pixels (default: 640)
      --height N          frame height in pixels (default: 360)
      --fps F             frames per second (default: 30)
      --duration T        animation duration in seconds (default: last
                          keyframe time); at least one frame is rendered
      --frames N          render exactly N frames at times 0, 1/fps, ...
                          (overrides the count derived from --duration)
      --interpolation M   linear | spline (default: linear)
      --pan-timing M      screen | time (default: screen); 'screen' moves the
                          center in a zoom-compensated parameter so the
                          apparent pan speed stays even while zooming, while
                          'time' interpolates the center directly in time
      --tone M            equalize | viewer (default: equalize); equalize
                          spreads the escaped pixels of each frame over the
                          full gray range by escape-depth rank (histogram
                          equalization), keeping a broad gradient at deep
                          zooms; viewer uses the viewer's min/max log mapping
      --precision P       auto | float | double | 256 | 512 | 1024
                          (default: auto; auto picks the least precision that
                          resolves the deepest zoom, starting at double)
      --max-iter N        escape iteration limit (default: 0 = automatic,
                          the viewer's log-zoom formula, 256..4096)
      --trajectory PATH   trajectory CSV file or directory (repeatable;
                          positional arguments after the keyframes file work
                          the same way)
      --landing-points    draw landing-point x markers from sibling
                          landpoint CSV files (default)
      --no-landing-points do not draw landing-point markers
      --format F          mp4 | gif | both | frames (default: mp4);
                          'frames' only renders the PNG images
      --crf N             x264 constant rate factor for MP4, 0..51
                          (default: 18)
      --preset NAME       x264 preset for MP4 (default: medium)
      --ffmpeg PATH       ffmpeg executable (default: ffmpeg from PATH)
      --compose-only      skip rendering and assemble the existing frames
      --clean-frames      delete the frame directory after composing
      --quiet             do not print per-frame progress
  -h, --help              show this help

Outputs
  DIR/NAME_frames/frame_000001.png, ...   generated frames
  DIR/NAME.gif                            when --format gif or both
  DIR/NAME.mp4                            when --format mp4 or both

MP4 output uses libx264 with yuv420p and therefore needs even width and
height.  ffmpeg is required for GIF/MP4 composition; rendering frames only
needs no external program.
)";

Options parse_options(int argc, char** argv) {
    Options options;
    std::vector<std::string> positional;
    bool end_of_options = false;

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (end_of_options) {
            positional.push_back(argument);
            continue;
        }
        if (argument == "--") {
            end_of_options = true;
            continue;
        }
        if (argument == "-h" || argument == "--help") {
            std::cout << kUsage;
            std::exit(0);
        }
        if (argument.empty() || argument[0] != '-' || argument == "-") {
            positional.push_back(argument);
            continue;
        }

        std::string name = argument;
        bool has_inline_value = false;
        std::string inline_value;
        const std::size_t equals = argument.find('=');
        if (argument.rfind("--", 0) == 0 && equals != std::string::npos) {
            name = argument.substr(0, equals);
            inline_value = argument.substr(equals + 1);
            has_inline_value = true;
        }
        const auto take_value = [&]() -> std::string {
            if (has_inline_value) {
                return inline_value;
            }
            if (i + 1 >= argc) {
                throw std::runtime_error("option " + name +
                                         " requires a value");
            }
            return argv[++i];
        };
        const auto reject_value = [&]() {
            if (has_inline_value) {
                throw std::runtime_error("option " + name +
                                         " does not take a value");
            }
        };
        const auto positive_int = [&](const std::string& text,
                                      const std::string& what) -> long long {
            errno = 0;
            char* end = nullptr;
            const long long value = std::strtoll(text.c_str(), &end, 10);
            if (text.empty() || end == text.c_str() || *end != '\0' ||
                errno == ERANGE || value <= 0) {
                throw std::runtime_error(what + " must be a positive integer");
            }
            return value;
        };
        const auto nonnegative_int = [&](const std::string& text,
                                         const std::string& what) -> long long {
            errno = 0;
            char* end = nullptr;
            const long long value = std::strtoll(text.c_str(), &end, 10);
            if (text.empty() || end == text.c_str() || *end != '\0' ||
                errno == ERANGE || value < 0) {
                throw std::runtime_error(
                    what + " must be a non-negative integer");
            }
            return value;
        };
        const auto positive_double = [&](const std::string& text,
                                         const std::string& what) -> double {
            double value = 0.0;
            if (!parse_double_strict(text, value) || !(value > 0.0)) {
                throw std::runtime_error(what + " must be a positive number");
            }
            return value;
        };

        if (name == "-o" || name == "--output") {
            options.output_dir = take_value();
        } else if (name == "--name") {
            options.name = take_value();
        } else if (name == "--width") {
            const long long value =
                positive_int(take_value(), "width");
            if (value > 65535) {
                throw std::runtime_error("width must be at most 65535");
            }
            options.width = static_cast<int>(value);
        } else if (name == "--height") {
            const long long value =
                positive_int(take_value(), "height");
            if (value > 65535) {
                throw std::runtime_error("height must be at most 65535");
            }
            options.height = static_cast<int>(value);
        } else if (name == "--fps") {
            options.fps = positive_double(take_value(), "fps");
        } else if (name == "--duration") {
            const std::string text = take_value();
            double value = 0.0;
            if (!parse_double_strict(text, value) || value < 0.0) {
                throw std::runtime_error(
                    "duration must be a non-negative number");
            }
            options.duration_set = true;
            options.duration = value;
        } else if (name == "--frames") {
            options.frames = positive_int(take_value(), "frames");
            options.frames_set = true;
        } else if (name == "--interpolation") {
            const std::string value = lowercase(take_value());
            if (value == "linear" || value == "polyline") {
                options.interpolation = Interpolation::Linear;
            } else if (value == "spline") {
                options.interpolation = Interpolation::Spline;
            } else {
                throw std::runtime_error(
                    "interpolation must be linear or spline");
            }
        } else if (name == "--pan-timing") {
            const std::string value = lowercase(take_value());
            if (value == "screen") {
                options.pan_timing = PanTiming::Screen;
            } else if (value == "time" || value == "world") {
                options.pan_timing = PanTiming::Time;
            } else {
                throw std::runtime_error(
                    "pan-timing must be screen or time");
            }
        } else if (name == "--tone") {
            const std::string value = lowercase(take_value());
            if (value != "equalize" && value != "viewer") {
                throw std::runtime_error(
                    "tone must be equalize or viewer");
            }
            options.tone = value;
        } else if (name == "--precision") {
            const std::string value = lowercase(take_value());
            if (value != "auto" && value != "float" && value != "double" &&
                value != "256" && value != "512" && value != "1024") {
                throw std::runtime_error(
                    "precision must be auto, float, double, 256, 512 or 1024");
            }
            options.precision = value;
        } else if (name == "--max-iter") {
            const long long value =
                nonnegative_int(take_value(), "max-iter");
            if (value > std::numeric_limits<int>::max()) {
                throw std::runtime_error("max-iter is too large");
            }
            options.max_iterations = static_cast<int>(value);
        } else if (name == "--trajectory" || name == "--traj") {
            options.trajectory_inputs.push_back(take_value());
        } else if (name == "--landing-points" ||
                   name == "--landing" || name == "--landpoints") {
            reject_value();
            options.draw_landing = true;
        } else if (name == "--no-landing-points" ||
                   name == "--no-landing" || name == "--no-landpoints") {
            reject_value();
            options.draw_landing = false;
        } else if (name == "--format") {
            const std::string value = lowercase(take_value());
            if (value != "mp4" && value != "gif" && value != "both" &&
                value != "frames" && value != "none") {
                throw std::runtime_error(
                    "format must be mp4, gif, both or frames");
            }
            options.format = value == "none" ? "frames" : value;
        } else if (name == "--crf") {
            const long long value = nonnegative_int(take_value(), "crf");
            if (value > 51) {
                throw std::runtime_error("crf must be between 0 and 51");
            }
            options.crf = static_cast<int>(value);
        } else if (name == "--preset") {
            options.preset = take_value();
        } else if (name == "--ffmpeg") {
            options.ffmpeg = take_value();
        } else if (name == "--compose-only") {
            reject_value();
            options.compose_only = true;
        } else if (name == "--clean-frames") {
            reject_value();
            options.clean_frames = true;
        } else if (name == "--quiet") {
            reject_value();
            options.quiet = true;
        } else {
            throw std::runtime_error("unknown option: " + argument);
        }
    }

    if (positional.empty()) {
        throw std::runtime_error(
            "expected a keyframes file (use --help for usage)");
    }
    options.keyframe_file = positional.front();
    for (std::size_t i = 1; i < positional.size(); ++i) {
        options.trajectory_inputs.push_back(positional[i]);
    }
    return options;
}

// ---------------------------------------------------------------------------
// Keyframe loading

std::vector<Keyframe> load_keyframes(const std::string& path,
                                     PanTiming pan_timing) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open keyframes file: " + path);
    }

    std::vector<Keyframe> keys;
    std::string line;
    int line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (line_number == 1 && line.size() >= 3 &&
            line.compare(0, 3, "\xEF\xBB\xBF") == 0) {
            line.erase(0, 3);
        }
        const std::size_t comment = line.find('#');
        if (comment != std::string::npos) {
            line.erase(comment);
        }
        std::replace(line.begin(), line.end(), ',', ' ');
        std::replace(line.begin(), line.end(), ';', ' ');

        std::istringstream tokens_stream(line);
        std::vector<std::string> tokens;
        std::string token;
        while (tokens_stream >> token) {
            tokens.push_back(token);
        }
        if (tokens.empty()) {
            continue;
        }
        const std::string where =
            path + ":" + std::to_string(line_number) + ": ";
        if (tokens.size() != 4) {
            throw std::runtime_error(
                where + "expected 4 fields: time center_re center_im zoom");
        }
        double time = 0.0;
        if (!parse_double_strict(tokens[0], time) || time < 0.0) {
            throw std::runtime_error(
                where + "time must be a non-negative number");
        }
        if (!keys.empty() && !(time > keys.back().time)) {
            throw std::runtime_error(
                where + "keyframe times must be strictly increasing");
        }
        for (std::size_t i = 1; i < 4; ++i) {
            if (!is_decimal_token(tokens[i])) {
                throw std::runtime_error(
                    where + "invalid decimal number: " + tokens[i]);
            }
        }
        double zoom_double = 0.0;
        if (!parse_double_strict(tokens[3], zoom_double) ||
            !(zoom_double > 0.0)) {
            throw std::runtime_error(
                where + "zoom must be a positive number representable as "
                        "double");
        }
        try {
            keys.emplace_back(kCoordinatePrecisionBits, time, tokens[1],
                              tokens[2], tokens[3]);
        } catch (const std::exception& error) {
            throw std::runtime_error(where + error.what());
        }
    }
    if (keys.empty()) {
        throw std::runtime_error("no keyframes found in " + path);
    }
    build_tangents(keys, pan_timing);
    return keys;
}

// ---------------------------------------------------------------------------
// Frame count, precision selection and rendering

long long compute_frame_count(const Options& options, double duration) {
    if (options.frames_set) {
        return options.frames;
    }
    const double product = duration * options.fps;
    if (!std::isfinite(product) || product > 9.0e15) {
        throw std::runtime_error("duration * fps is too large");
    }
    long long frames = std::llround(product);
    if (frames < 1) {
        frames = 1;
    }
    return frames;
}

int fractional_bits(mandelbrot::Precision precision) {
    switch (precision) {
    case mandelbrot::Precision::Float:
        return 22;
    case mandelbrot::Precision::Double:
        return 51;
    case mandelbrot::Precision::Bits256:
    case mandelbrot::Precision::Bits512:
    case mandelbrot::Precision::Bits1024:
        // The fixed-point CUDA path reserves 16 integer bits (including the
        // sign); the CPU MPFR path has at least as much room.
        return mandelbrot::precision_bits(precision) - 16;
    }
    return 0;
}

int required_fractional_bits(double scale) {
    if (!(scale > 1.0)) {
        return 0;
    }
    const double bits = std::ceil(std::log2(scale)) + 4.0;
    if (!std::isfinite(bits) || bits <= 0.0) {
        return 0;
    }
    if (bits > static_cast<double>(std::numeric_limits<int>::max())) {
        return std::numeric_limits<int>::max();
    }
    return static_cast<int>(bits);
}

mandelbrot::Precision auto_precision(int required_bits) {
    if (required_bits <= fractional_bits(mandelbrot::Precision::Double)) {
        return mandelbrot::Precision::Double;
    }
    if (required_bits <= fractional_bits(mandelbrot::Precision::Bits256)) {
        return mandelbrot::Precision::Bits256;
    }
    if (required_bits <= fractional_bits(mandelbrot::Precision::Bits512)) {
        return mandelbrot::Precision::Bits512;
    }
    return mandelbrot::Precision::Bits1024;
}

mandelbrot::Precision parse_precision(const std::string& name) {
    if (name == "float") {
        return mandelbrot::Precision::Float;
    }
    if (name == "double") {
        return mandelbrot::Precision::Double;
    }
    if (name == "256") {
        return mandelbrot::Precision::Bits256;
    }
    if (name == "512") {
        return mandelbrot::Precision::Bits512;
    }
    return mandelbrot::Precision::Bits1024;
}

void viewport_for(const BigFloat& center_x, const BigFloat& center_y,
                  const BigFloat& zoom, int width, int height,
                  BigFloat& left, BigFloat& top, BigFloat& pixel_size,
                  BigFloat& scale) {
    const mpfr_prec_t precision = mpfr_get_prec(zoom.get());
    const int shorter = std::min(width, height);

    // The viewer keeps `scale` in pixels per complex-plane unit and maps the
    // shorter side to six units at its initial zoom.  Reuse the same mapping.
    mpfr_mul_ui(scale.get(), zoom.get(), static_cast<unsigned long>(shorter),
                MPFR_RNDN);
    mpfr_div_ui(scale.get(), scale.get(),
                static_cast<unsigned long>(kBaseViewSpan), MPFR_RNDN);
    mpfr_ui_div(pixel_size.get(), 1, scale.get(), MPFR_RNDN);

    BigFloat half_width(precision);
    BigFloat half_height(precision);
    mpfr_mul_ui(half_width.get(), pixel_size.get(),
                static_cast<unsigned long>(width), MPFR_RNDN);
    mpfr_div_ui(half_width.get(), half_width.get(), 2, MPFR_RNDN);
    mpfr_mul_ui(half_height.get(), pixel_size.get(),
                static_cast<unsigned long>(height), MPFR_RNDN);
    mpfr_div_ui(half_height.get(), half_height.get(), 2, MPFR_RNDN);
    mpfr_sub(left.get(), center_x.get(), half_width.get(), MPFR_RNDN);
    mpfr_add(top.get(), center_y.get(), half_height.get(), MPFR_RNDN);
}

struct FrameStats {
    int iterations = 0;
    bool used_cuda = false;
    bool all_interior = false;
    double render_ms = 0.0;
};

// ---------------------------------------------------------------------------
// PNG writer: 8-bit grayscale, uncompressed (stored) deflate blocks.

std::uint32_t crc32_update(std::uint32_t crc, const unsigned char* data,
                           std::size_t size) {
    static std::uint32_t table[256];
    static bool table_ready = false;
    if (!table_ready) {
        for (std::uint32_t n = 0; n < 256; ++n) {
            std::uint32_t c = n;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) != 0u ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[n] = c;
        }
        table_ready = true;
    }
    for (std::size_t i = 0; i < size; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

void append_u32_be(std::vector<unsigned char>& out, std::uint32_t value) {
    out.push_back(static_cast<unsigned char>((value >> 24) & 0xFFu));
    out.push_back(static_cast<unsigned char>((value >> 16) & 0xFFu));
    out.push_back(static_cast<unsigned char>((value >> 8) & 0xFFu));
    out.push_back(static_cast<unsigned char>(value & 0xFFu));
}

void append_png_chunk(std::vector<unsigned char>& png, const char type[4],
                      const std::vector<unsigned char>& data) {
    append_u32_be(png, static_cast<std::uint32_t>(data.size()));
    const std::size_t type_start = png.size();
    png.insert(png.end(), type, type + 4);
    png.insert(png.end(), data.begin(), data.end());
    std::uint32_t crc = 0xFFFFFFFFu;
    crc = crc32_update(crc, png.data() + type_start,
                       static_cast<std::size_t>(4) + data.size());
    append_u32_be(png, crc ^ 0xFFFFFFFFu);
}

std::uint32_t adler32(const std::vector<unsigned char>& data) {
    std::uint32_t a = 1;
    std::uint32_t b = 0;
    std::size_t offset = 0;
    while (offset < data.size()) {
        const std::size_t chunk =
            std::min<std::size_t>(5552, data.size() - offset);
        for (std::size_t i = 0; i < chunk; ++i) {
            a += data[offset + i];
            b += a;
        }
        a %= 65521u;
        b %= 65521u;
        offset += chunk;
    }
    return (b << 16) | a;
}

bool write_png(const fs::path& path, int width, int height, int channels,
               const std::vector<unsigned char>& pixels, std::string& error) {
    if (channels != 1 && channels != 3) {
        error = "unsupported PNG channel count";
        return false;
    }
    const std::size_t row_bytes =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
    if (width <= 0 || height <= 0 ||
        pixels.size() != row_bytes * static_cast<std::size_t>(height)) {
        error = "invalid image dimensions or pixel count";
        return false;
    }
    const std::size_t row_size = row_bytes + 1;
    if (static_cast<std::size_t>(height) >
        std::numeric_limits<std::size_t>::max() / row_size) {
        error = "image is too large";
        return false;
    }

    // Filter type 0 (None) at the start of every scanline.
    std::vector<unsigned char> raw(row_size *
                                   static_cast<std::size_t>(height));
    for (int y = 0; y < height; ++y) {
        unsigned char* row =
            raw.data() + static_cast<std::size_t>(y) * row_size;
        row[0] = 0;
        std::memcpy(row + 1,
                    pixels.data() + static_cast<std::size_t>(y) * row_bytes,
                    row_bytes);
    }

    // A zlib stream made of stored (uncompressed) deflate blocks.  This keeps
    // the writer self-contained while producing a standard PNG file.
    std::vector<unsigned char> zlib;
    zlib.reserve(raw.size() + raw.size() / 65535 * 5 + 8);
    zlib.push_back(0x78);
    zlib.push_back(0x01);
    std::size_t offset = 0;
    do {
        const std::size_t chunk =
            std::min<std::size_t>(65535, raw.size() - offset);
        const bool final_block = offset + chunk == raw.size();
        zlib.push_back(final_block ? 0x01 : 0x00);
        const std::uint16_t length = static_cast<std::uint16_t>(chunk);
        const std::uint16_t inverse = static_cast<std::uint16_t>(~length);
        zlib.push_back(static_cast<unsigned char>(length & 0xFFu));
        zlib.push_back(static_cast<unsigned char>((length >> 8) & 0xFFu));
        zlib.push_back(static_cast<unsigned char>(inverse & 0xFFu));
        zlib.push_back(static_cast<unsigned char>((inverse >> 8) & 0xFFu));
        zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(offset),
                    raw.begin() +
                        static_cast<std::ptrdiff_t>(offset + chunk));
        offset += chunk;
    } while (offset < raw.size());
    append_u32_be(zlib, adler32(raw));
    if (zlib.size() >
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        error = "PNG image data exceeds the format's chunk size limit";
        return false;
    }

    std::vector<unsigned char> png;
    static const unsigned char signature[8] = {137, 80, 78, 71,
                                               13,  10, 26, 10};
    png.insert(png.end(), signature, signature + 8);

    std::vector<unsigned char> ihdr;
    append_u32_be(ihdr, static_cast<std::uint32_t>(width));
    append_u32_be(ihdr, static_cast<std::uint32_t>(height));
    ihdr.push_back(8); // bit depth
    ihdr.push_back(channels == 1 ? 0 : 2); // grayscale or RGB
    ihdr.push_back(0); // compression method
    ihdr.push_back(0); // filter method
    ihdr.push_back(0); // interlace method
    append_png_chunk(png, "IHDR", ihdr);
    append_png_chunk(png, "IDAT", zlib);
    append_png_chunk(png, "IEND", std::vector<unsigned char>());

    std::ofstream output(path, std::ios::binary);
    if (!output) {
        error = "cannot create " + path.string();
        return false;
    }
    output.write(reinterpret_cast<const char*>(png.data()),
                 static_cast<std::streamsize>(png.size()));
    output.close();
    if (!output) {
        error = "failed to write " + path.string();
        return false;
    }
    return true;
}

bool write_png_gray(const fs::path& path, int width, int height,
                    const std::vector<unsigned char>& pixels,
                    std::string& error) {
    return write_png(path, width, height, 1, pixels, error);
}

bool write_png_rgb(const fs::path& path, int width, int height,
                   const std::vector<unsigned char>& pixels,
                   std::string& error) {
    return write_png(path, width, height, 3, pixels, error);
}

// ---------------------------------------------------------------------------
// Trajectory overlay

bool clip_segment(double& x0, double& y0, double& x1, double& y1,
                  double xmin, double ymin, double xmax, double ymax) {
    const double dx = x1 - x0;
    const double dy = y1 - y0;
    double t0 = 0.0;
    double t1 = 1.0;
    auto clip_edge = [&](double p, double q) -> bool {
        if (p == 0.0) {
            return q >= 0.0;
        }
        const double r = q / p;
        if (p < 0.0) {
            if (r > t1) {
                return false;
            }
            if (r > t0) {
                t0 = r;
            }
        } else {
            if (r < t0) {
                return false;
            }
            if (r < t1) {
                t1 = r;
            }
        }
        return true;
    };
    if (!clip_edge(-dx, x0 - xmin) || !clip_edge(dx, xmax - x0) ||
        !clip_edge(-dy, y0 - ymin) || !clip_edge(dy, ymax - y0)) {
        return false;
    }
    const double nx0 = x0 + t0 * dx;
    const double ny0 = y0 + t0 * dy;
    const double nx1 = x0 + t1 * dx;
    const double ny1 = y0 + t1 * dy;
    x0 = nx0;
    y0 = ny0;
    x1 = nx1;
    y1 = ny1;
    return true;
}

void blend_pixel(std::vector<unsigned char>& pixels, int width, int height,
                 int x, int y, const Rgb& color, double alpha) {
    if (x < 0 || y < 0 || x >= width || y >= height || !(alpha > 0.0)) {
        return;
    }
    if (alpha > 1.0) {
        alpha = 1.0;
    }
    const std::size_t offset =
        (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
         static_cast<std::size_t>(x)) *
        3;
    const unsigned char channels[3] = {color.r, color.g, color.b};
    for (std::size_t c = 0; c < 3; ++c) {
        const double base = pixels[offset + c];
        pixels[offset + c] = static_cast<unsigned char>(
            std::lround(base + (channels[c] - base) * alpha));
    }
}

void set_overlay_coordinate(BigFloat& out, const std::string& text,
                            double fallback) {
    if (!text.empty() &&
        mpfr_set_str(out.get(), text.c_str(), 10, MPFR_RNDN) == 0 &&
        mpfr_number_p(out.get())) {
        return;
    }
    mpfr_set_d(out.get(), fallback, MPFR_RNDN);
}

// Project a trajectory point with the same full-precision view transform the
// renderer uses, so overlays stay aligned at deep zooms.  The point text is
// preferred over its double approximation, which matters for landing-point
// CSVs that carry hundreds of digits.
bool project_overlay_point(const Point& point, const BigFloat& left,
                           const BigFloat& top, const BigFloat& pixel_size,
                           double& sx, double& sy) {
    const mpfr_prec_t precision = mpfr_get_prec(left.get());
    BigFloat x(precision);
    BigFloat y(precision);
    BigFloat offset(precision);
    set_overlay_coordinate(x, point.x_text, point.x);
    set_overlay_coordinate(y, point.y_text, point.y);
    mpfr_sub(offset.get(), x.get(), left.get(), MPFR_RNDN);
    mpfr_div(offset.get(), offset.get(), pixel_size.get(), MPFR_RNDN);
    sx = mpfr_get_d(offset.get(), MPFR_RNDN);
    mpfr_sub(offset.get(), top.get(), y.get(), MPFR_RNDN);
    mpfr_div(offset.get(), offset.get(), pixel_size.get(), MPFR_RNDN);
    sy = mpfr_get_d(offset.get(), MPFR_RNDN);
    return std::isfinite(sx) && std::isfinite(sy);
}

bool point_visible(double sx, double sy, int width, int height) {
    // Compare before rounding so a far-away point cannot overflow the
    // integer conversion; lround(x) is in [0, n) exactly for this range.
    return sx >= -0.5 && sy >= -0.5 &&
           sx < static_cast<double>(width) - 0.5 &&
           sy < static_cast<double>(height) - 0.5;
}

void draw_overlay_line(std::vector<unsigned char>& pixels, int width,
                       int height, double x0, double y0, double x1, double y1,
                       const Rgb& color) {
    if (!clip_segment(x0, y0, x1, y1, 0.0, 0.0,
                      static_cast<double>(width) - 1.0,
                      static_cast<double>(height) - 1.0)) {
        return;
    }
    const double dx = x1 - x0;
    const double dy = y1 - y0;
    const double length = std::hypot(dx, dy);
    if (!(length > 0.0) || !std::isfinite(length)) {
        return;
    }
    // Sample the segment at half-pixel intervals and splat a small
    // anti-aliased brush; this keeps lines smooth at any angle.
    const long long samples =
        std::max<long long>(1, static_cast<long long>(std::ceil(length * 2.0)));
    for (long long i = 0; i <= samples; ++i) {
        const double t = static_cast<double>(i) /
                         static_cast<double>(samples);
        const double cx = x0 + dx * t;
        const double cy = y0 + dy * t;
        const int x_min = static_cast<int>(std::floor(cx - 1.5));
        const int x_max = static_cast<int>(std::ceil(cx + 1.5));
        const int y_min = static_cast<int>(std::floor(cy - 1.5));
        const int y_max = static_cast<int>(std::ceil(cy + 1.5));
        for (int y = y_min; y <= y_max; ++y) {
            for (int x = x_min; x <= x_max; ++x) {
                const double px = static_cast<double>(x) + 0.5 - cx;
                const double py = static_cast<double>(y) + 0.5 - cy;
                const double coverage =
                    1.1 - std::sqrt(px * px + py * py);
                if (coverage > 0.0) {
                    blend_pixel(pixels, width, height, x, y, color,
                                coverage);
                }
            }
        }
    }
}

void draw_overlay_square(std::vector<unsigned char>& pixels, int width,
                         int height, double cx, double cy, int half_size,
                         const Rgb& color) {
    const int px = static_cast<int>(std::lround(cx));
    const int py = static_cast<int>(std::lround(cy));
    for (int y = py - half_size; y <= py + half_size; ++y) {
        for (int x = px - half_size; x <= px + half_size; ++x) {
            blend_pixel(pixels, width, height, x, y, color, 1.0);
        }
    }
}

void draw_overlay_circle(std::vector<unsigned char>& pixels, int width,
                         int height, double cx, double cy, double radius,
                         const Rgb& color) {
    const int x_min = static_cast<int>(std::floor(cx - radius - 1.0));
    const int x_max = static_cast<int>(std::ceil(cx + radius + 1.0));
    const int y_min = static_cast<int>(std::floor(cy - radius - 1.0));
    const int y_max = static_cast<int>(std::ceil(cy + radius + 1.0));
    for (int y = y_min; y <= y_max; ++y) {
        for (int x = x_min; x <= x_max; ++x) {
            const double px = static_cast<double>(x) + 0.5 - cx;
            const double py = static_cast<double>(y) + 0.5 - cy;
            const double coverage =
                radius + 0.5 - std::sqrt(px * px + py * py);
            if (coverage > 0.0) {
                blend_pixel(pixels, width, height, x, y, color, coverage);
            }
        }
    }
}

void draw_overlay_cross(std::vector<unsigned char>& pixels, int width,
                        int height, double cx, double cy, int half_size,
                        const Rgb& color) {
    for (int offset = 0; offset < 2; ++offset) {
        const double shift = static_cast<double>(offset);
        draw_overlay_line(pixels, width, height, cx - half_size + shift,
                          cy - half_size, cx + half_size + shift,
                          cy + half_size, color);
        draw_overlay_line(pixels, width, height, cx - half_size + shift,
                          cy + half_size, cx + half_size + shift,
                          cy - half_size, color);
    }
}

void draw_trajectory_overlay(std::vector<unsigned char>& pixels, int width,
                             int height,
                             const std::vector<Trajectory>& trajectories,
                             bool draw_landing, const BigFloat& left,
                             const BigFloat& top,
                             const BigFloat& pixel_size) {
    // The viewer highlights intermediate vertices only when the view is so
    // zoomed in that fewer than five trajectory points are visible.
    std::size_t visible_points = 0;
    for (const Trajectory& trajectory : trajectories) {
        for (const Point& point : trajectory.points) {
            double sx = 0.0;
            double sy = 0.0;
            if (project_overlay_point(point, left, top, pixel_size, sx, sy) &&
                point_visible(sx, sy, width, height)) {
                ++visible_points;
            }
        }
        if (draw_landing) {
            for (const Point& point : trajectory.land_points) {
                double sx = 0.0;
                double sy = 0.0;
                if (project_overlay_point(point, left, top, pixel_size, sx,
                                          sy) &&
                    point_visible(sx, sy, width, height)) {
                    ++visible_points;
                }
            }
        }
    }

    for (std::size_t i = 0; i < trajectories.size(); ++i) {
        const Trajectory& trajectory = trajectories[i];
        const Rgb color = trajectory_palette_color(i);
        const std::vector<Point>& points = trajectory.points;
        bool previous_valid = false;
        double previous_x = 0.0;
        double previous_y = 0.0;
        for (const Point& point : points) {
            double current_x = 0.0;
            double current_y = 0.0;
            const bool current_valid =
                project_overlay_point(point, left, top, pixel_size,
                                      current_x, current_y);
            if (previous_valid && current_valid) {
                draw_overlay_line(pixels, width, height, previous_x,
                                  previous_y, current_x, current_y, color);
            }
            previous_valid = current_valid;
            previous_x = current_x;
            previous_y = current_y;
        }
    }

    if (visible_points < 5) {
        for (std::size_t i = 0; i < trajectories.size(); ++i) {
            const Trajectory& trajectory = trajectories[i];
            const Rgb color = trajectory_palette_color(i);
            for (std::size_t j = 1;
                 j + 1 < trajectory.points.size(); ++j) {
                double sx = 0.0;
                double sy = 0.0;
                if (project_overlay_point(trajectory.points[j], left, top,
                                          pixel_size, sx, sy) &&
                    point_visible(sx, sy, width, height)) {
                    draw_overlay_circle(pixels, width, height, sx, sy, 3.0,
                                        color);
                }
            }
        }
    }

    for (std::size_t i = 0; i < trajectories.size(); ++i) {
        const Trajectory& trajectory = trajectories[i];
        const std::vector<Point>& points = trajectory.points;
        if (points.empty()) {
            continue;
        }
        const Rgb color = trajectory_palette_color(i);
        double sx = 0.0;
        double sy = 0.0;
        if (points.size() == 1) {
            if (project_overlay_point(points.front(), left, top, pixel_size,
                                      sx, sy) &&
                point_visible(sx, sy, width, height)) {
                draw_overlay_circle(pixels, width, height, sx, sy, 3.0,
                                    color);
            }
            continue;
        }
        if (project_overlay_point(points.front(), left, top, pixel_size, sx,
                                  sy) &&
            point_visible(sx, sy, width, height)) {
            draw_overlay_square(pixels, width, height, sx, sy, 2, color);
        }
        if (project_overlay_point(points.back(), left, top, pixel_size, sx,
                                  sy) &&
            point_visible(sx, sy, width, height)) {
            draw_overlay_circle(pixels, width, height, sx, sy, 3.0, color);
        }
    }

    if (!draw_landing) {
        return;
    }
    for (std::size_t i = 0; i < trajectories.size(); ++i) {
        const Trajectory& trajectory = trajectories[i];
        if (trajectory.land_points.empty()) {
            continue;
        }
        const Rgb color = trajectory_palette_color(i);
        for (const Point& point : trajectory.land_points) {
            double sx = 0.0;
            double sy = 0.0;
            if (project_overlay_point(point, left, top, pixel_size, sx, sy) &&
                point_visible(sx, sy, width, height)) {
                draw_overlay_cross(pixels, width, height, sx, sy, 6, color);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Frame rendering

std::string frame_filename(long long index) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "frame_%06lld.png", index);
    return buffer;
}

bool render_frame(const Options& options, mandelbrot::Precision precision,
                  const std::vector<Keyframe>& keys, double time,
                  const std::vector<Trajectory>& trajectories,
                  bool draw_landing,
                  const fs::path& path, FrameStats& stats,
                  std::string& error) {
    const mpfr_prec_t coordinate_precision = kCoordinatePrecisionBits;
    BigFloat center_x(coordinate_precision);
    BigFloat center_y(coordinate_precision);
    BigFloat zoom(coordinate_precision);
    sample_keyframes(keys, time, options.interpolation, options.pan_timing,
                     center_x, center_y, zoom);

    BigFloat left(coordinate_precision);
    BigFloat top(coordinate_precision);
    BigFloat pixel_size(coordinate_precision);
    BigFloat scale(coordinate_precision);
    viewport_for(center_x, center_y, zoom, options.width, options.height,
                 left, top, pixel_size, scale);

    const double scale_double = mpfr_get_d(scale.get(), MPFR_RNDN);
    const double left_double = mpfr_get_d(left.get(), MPFR_RNDN);
    const double top_double = mpfr_get_d(top.get(), MPFR_RNDN);
    const double pixel_double = mpfr_get_d(pixel_size.get(), MPFR_RNDN);
    if (!(scale_double > 0.0) || !std::isfinite(scale_double) ||
        !std::isfinite(left_double) || !std::isfinite(top_double) ||
        !(pixel_double > 0.0) || !std::isfinite(pixel_double)) {
        error = "view does not fit the renderer's double range at time " +
                format_number(time) +
                "; use a larger zoom (the renderer supports roughly "
                "1e-300 to 1e300)";
        return false;
    }

    mandelbrot::RenderRequest request;
    request.width = options.width;
    request.height = options.height;
    request.left = left_double;
    request.top = top_double;
    request.pixel_width = pixel_double;
    request.pixel_height = pixel_double;
    request.precision = precision;
    request.max_iterations =
        options.max_iterations > 0
            ? options.max_iterations
            : mandelbrot::iterations_for_scale(scale_double);

    if (mandelbrot::precision_is_arbitrary(precision)) {
        request.left_text = format_mpfr_decimal(left.get());
        request.top_text = format_mpfr_decimal(top.get());
        request.pixel_width_text = format_mpfr_decimal(pixel_size.get());
        request.pixel_height_text = request.pixel_width_text;
    }

    const auto started = std::chrono::steady_clock::now();
    const mandelbrot::EscapeField field =
        mandelbrot::compute_escape(request);
    std::vector<unsigned char> pixels =
        options.tone == "equalize" ? mandelbrot::equalized_grayscale(field)
                                   : mandelbrot::grayscale(field);
    const auto finished = std::chrono::steady_clock::now();

    if (field.width != options.width || field.height != options.height ||
        pixels.size() !=
            static_cast<std::size_t>(options.width) *
                static_cast<std::size_t>(options.height)) {
        error = "renderer returned an invalid image";
        return false;
    }
    if (trajectories.empty()) {
        if (!write_png_gray(path, options.width, options.height, pixels,
                            error)) {
            return false;
        }
    } else {
        std::vector<unsigned char> rgb(pixels.size() * 3);
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            rgb[i * 3] = pixels[i];
            rgb[i * 3 + 1] = pixels[i];
            rgb[i * 3 + 2] = pixels[i];
        }
        draw_trajectory_overlay(rgb, options.width, options.height,
                                trajectories, draw_landing, left, top,
                                pixel_size);
        if (!write_png_rgb(path, options.width, options.height, rgb, error)) {
            return false;
        }
    }

    stats.iterations = request.max_iterations;
    stats.used_cuda = field.used_cuda;
    stats.all_interior = field.escaped_pixels == 0;
    stats.render_ms =
        std::chrono::duration<double, std::milli>(finished - started).count();
    return true;
}

// ---------------------------------------------------------------------------
// ffmpeg composition

bool frame_files_exist(const fs::path& frames_dir, long long frames,
                       std::string& error) {
    for (long long i = 1; i <= frames; ++i) {
        const fs::path frame = frames_dir / frame_filename(i);
        std::error_code ec;
        if (!fs::is_regular_file(frame, ec)) {
            error = "missing frame file: " + frame.string() +
                    " (render the frames first)";
            return false;
        }
    }
    return true;
}

void remove_old_frames(const fs::path& frames_dir) {
    std::error_code ec;
    for (const fs::directory_entry& entry :
         fs::directory_iterator(frames_dir, ec)) {
        if (ec) {
            break;
        }
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string filename = entry.path().filename().string();
        if (filename.rfind("frame_", 0) == 0 && entry.path().extension() == ".png") {
            std::error_code remove_error;
            fs::remove(entry.path(), remove_error);
            if (remove_error) {
                throw std::runtime_error("cannot remove old frame " +
                                         entry.path().string() + ": " +
                                         remove_error.message());
            }
        }
    }
    if (ec) {
        throw std::runtime_error("cannot scan frames directory " +
                                 frames_dir.string() + ": " + ec.message());
    }
}

std::string quote_argument(const std::string& argument) {
    if (argument.find_first_of(" \t\"'\\$`") == std::string::npos) {
        return argument;
    }
    std::string quoted = "\"";
    for (char c : argument) {
        if (c == '"') {
            quoted += "\\\"";
        } else {
            quoted.push_back(c);
        }
    }
    quoted.push_back('"');
    return quoted;
}

bool run_process(const std::vector<std::string>& arguments, bool quiet,
                 std::string& error) {
    if (!quiet) {
        std::cout << "running:";
        for (const std::string& argument : arguments) {
            std::cout << ' ' << quote_argument(argument);
        }
        std::cout << '\n';
    }

#ifdef _WIN32
    std::vector<const char*> argv;
    argv.reserve(arguments.size() + 1);
    for (const std::string& argument : arguments) {
        argv.push_back(argument.c_str());
    }
    argv.push_back(nullptr);
    const intptr_t result =
        _spawnvp(_P_WAIT, arguments.front().c_str(), argv.data());
    if (result < 0) {
        error = "cannot run " + arguments.front();
        return false;
    }
    if (result != 0) {
        error = arguments.front() + " exited with status " +
                std::to_string(static_cast<long long>(result));
        return false;
    }
    return true;
#else
    std::vector<char*> argv;
    argv.reserve(arguments.size() + 1);
    for (const std::string& argument : arguments) {
        argv.push_back(const_cast<char*>(argument.c_str()));
    }
    argv.push_back(nullptr);
    const pid_t child = fork();
    if (child < 0) {
        error = "cannot fork for " + arguments.front();
        return false;
    }
    if (child == 0) {
        execvp(arguments.front().c_str(), argv.data());
        std::perror(arguments.front().c_str());
        _exit(127);
    }
    int status = 0;
    for (;;) {
        const pid_t waited = waitpid(child, &status, 0);
        if (waited == child) {
            break;
        }
        if (waited < 0 && errno == EINTR) {
            continue;
        }
        error = "cannot wait for " + arguments.front();
        return false;
    }
    if (WIFEXITED(status)) {
        const int code = WEXITSTATUS(status);
        if (code != 0) {
            error = arguments.front() + " exited with status " +
                    std::to_string(code);
            if (code == 127) {
                error += " (executable not found; install ffmpeg or use "
                         "--ffmpeg)";
            }
            return false;
        }
        return true;
    }
    if (WIFSIGNALED(status)) {
        error = arguments.front() + " was terminated by signal " +
                std::to_string(WTERMSIG(status));
    } else {
        error = arguments.front() + " failed";
    }
    return false;
#endif
}

bool compose(const Options& options, const fs::path& frames_dir,
             long long frames, const std::string& format,
             const fs::path& output_path, std::string& error) {
    if (!frame_files_exist(frames_dir, frames, error)) {
        return false;
    }
    if (format == "mp4" && ((options.width % 2) != 0 ||
                            (options.height % 2) != 0)) {
        error = "MP4 output with libx264/yuv420p requires even width and "
                "height (" + std::to_string(options.width) + "x" +
                std::to_string(options.height) +
                " is odd); use --format gif or change the dimensions";
        return false;
    }

    std::vector<std::string> arguments;
    arguments.push_back(options.ffmpeg);
    arguments.push_back("-hide_banner");
    arguments.push_back("-loglevel");
    arguments.push_back("error");
    arguments.push_back("-y");
    arguments.push_back("-framerate");
    arguments.push_back(format_number(options.fps));
    arguments.push_back("-start_number");
    arguments.push_back("1");
    arguments.push_back("-i");
    arguments.push_back((frames_dir / "frame_%06d.png").string());
    if (format == "mp4") {
        arguments.push_back("-c:v");
        arguments.push_back("libx264");
        arguments.push_back("-preset");
        arguments.push_back(options.preset);
        arguments.push_back("-crf");
        arguments.push_back(std::to_string(options.crf));
        arguments.push_back("-pix_fmt");
        arguments.push_back("yuv420p");
        arguments.push_back("-movflags");
        arguments.push_back("+faststart");
    } else {
        arguments.push_back("-vf");
        arguments.push_back(
            "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse");
        arguments.push_back("-loop");
        arguments.push_back("0");
    }
    arguments.push_back("-frames:v");
    arguments.push_back(std::to_string(frames));
    arguments.push_back(output_path.string());

    return run_process(arguments, options.quiet, error);
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options effective = parse_options(argc, argv);
        if (effective.name.empty()) {
            effective.name =
                fs::path(effective.keyframe_file).stem().string();
        }
        if (effective.name.empty() || effective.name == "." ||
            effective.name == ".." ||
            effective.name.find('/') != std::string::npos ||
            effective.name.find('\\') != std::string::npos) {
            throw std::runtime_error(
                "name must be a non-empty file name without path separators");
        }
        if (effective.format == "frames" && effective.compose_only) {
            throw std::runtime_error(
                "--compose-only needs a format (mp4, gif or both)");
        }

        const std::vector<Keyframe> keys =
            load_keyframes(effective.keyframe_file, effective.pan_timing);
        std::vector<Trajectory> trajectories;
        if (!effective.trajectory_inputs.empty()) {
            std::vector<fs::path> inputs;
            inputs.reserve(effective.trajectory_inputs.size());
            for (const std::string& input :
                 effective.trajectory_inputs) {
                inputs.emplace_back(input);
            }
            LoadReport report = load_inputs(inputs);
            for (const std::string& warning : report.warnings) {
                std::cerr << "mandel-ray-anim: warning: " << warning
                          << '\n';
            }
            if (report.trajectories.empty()) {
                throw std::runtime_error(
                    "no valid trajectory CSV files loaded");
            }
            trajectories = std::move(report.trajectories);
            if (!effective.quiet) {
                std::size_t point_count = 0;
                std::size_t landing_count = 0;
                for (const Trajectory& trajectory : trajectories) {
                    point_count += trajectory.points.size();
                    landing_count += trajectory.land_points.size();
                }
                std::cout << "trajectories: " << trajectories.size()
                          << ", points: " << point_count
                          << ", landing points: " << landing_count
                          << (effective.draw_landing
                                  ? " (drawn)"
                                  : " (not drawn)")
                          << "\n";
            }
        }
        const double duration =
            effective.duration_set ? effective.duration : keys.back().time;
        const long long frames = compute_frame_count(effective, duration);

        const fs::path output_dir(effective.output_dir);
        const fs::path frames_dir =
            output_dir / (effective.name + "_frames");
        std::error_code directory_error;
        fs::create_directories(output_dir, directory_error);
        if (directory_error ||
            !fs::is_directory(output_dir, directory_error)) {
            throw std::runtime_error(
                "cannot create output directory " + output_dir.string());
        }

        if ((effective.format == "mp4" || effective.format == "both") &&
            ((effective.width % 2) != 0 ||
             (effective.height % 2) != 0)) {
            // Fail before spending time on rendering when the frames could
            // not be used.  (Also checked again by compose().)
            throw std::runtime_error(
                "MP4 output with libx264/yuv420p requires even width and "
                "height; use --format gif or change the dimensions");
        }

        // Figure out how much precision the deepest view needs.  This single
        // prepass also validates that every frame's zoom is representable.
        const mpfr_prec_t coordinate_precision = kCoordinatePrecisionBits;
        BigFloat sample_x(coordinate_precision);
        BigFloat sample_y(coordinate_precision);
        BigFloat sample_zoom(coordinate_precision);
        BigFloat sample_scale(coordinate_precision);
        double max_scale = 0.0;
        for (long long i = 0; i < frames; ++i) {
            const double time = static_cast<double>(i) / effective.fps;
            sample_keyframes(keys, time, effective.interpolation,
                             effective.pan_timing, sample_x, sample_y,
                             sample_zoom);
            mpfr_mul_ui(sample_scale.get(), sample_zoom.get(),
                        static_cast<unsigned long>(
                            std::min(effective.width, effective.height)),
                        MPFR_RNDN);
            mpfr_div_ui(sample_scale.get(), sample_scale.get(),
                        static_cast<unsigned long>(kBaseViewSpan),
                        MPFR_RNDN);
            const double scale =
                mpfr_get_d(sample_scale.get(), MPFR_RNDN);
            if (!(scale > 0.0) || !std::isfinite(scale)) {
                throw std::runtime_error(
                    "zoom at frame " + std::to_string(i + 1) + " (time " +
                    format_number(time) +
                    ") does not fit the renderer's double range");
            }
            max_scale = std::max(max_scale, scale);
        }
        const int required_bits = required_fractional_bits(max_scale);
        mandelbrot::Precision precision;
        if (effective.precision == "auto") {
            precision = auto_precision(required_bits);
        } else {
            precision = parse_precision(effective.precision);
        }
        if (required_bits > fractional_bits(precision)) {
            std::cerr
                << "warning: the animation's deepest view needs about "
                << required_bits << " fractional bits, but precision "
                << mandelbrot::precision_name(precision)
                << " provides " << fractional_bits(precision)
                << " bits; fine detail may be lost.  Use --precision "
                << "256/512/1024 or auto.\n";
        }

        if (!effective.quiet) {
            const std::string iterations_text =
                effective.max_iterations > 0
                    ? std::to_string(effective.max_iterations)
                    : "auto";
            std::cout << "keyframes: " << keys.size() << ", frames: "
                      << frames << ", fps: " << format_number(effective.fps)
                      << ", duration: "
                      << format_number(static_cast<double>(frames) /
                                       effective.fps)
                      << " s\n";
            std::cout << "interpolation: "
                      << (effective.interpolation == Interpolation::Linear
                              ? "linear"
                              : "spline")
                      << ", pan timing: "
                      << (effective.pan_timing == PanTiming::Screen
                              ? "screen"
                              : "time")
                      << ", tone: " << effective.tone
                      << ", precision: "
                      << mandelbrot::precision_name(precision)
                      << (effective.precision == "auto" ? " (auto)" : "")
                      << ", max iterations: " << iterations_text << "\n";
            std::cout << "frames directory: " << frames_dir.string() << "\n";
        }

        if (effective.compose_only) {
            if (!fs::is_directory(frames_dir)) {
                throw std::runtime_error(
                    "frames directory does not exist: " +
                    frames_dir.string());
            }
            std::string error;
            if (!frame_files_exist(frames_dir, frames, error)) {
                throw std::runtime_error(error);
            }
        } else {
            fs::create_directories(frames_dir, directory_error);
            if (directory_error ||
                !fs::is_directory(frames_dir, directory_error)) {
                throw std::runtime_error(
                    "cannot create frames directory " +
                    frames_dir.string());
            }
            remove_old_frames(frames_dir);

            const long long progress_step =
                std::max<long long>(1, frames / 20);
            bool warned_all_interior = false;
            for (long long i = 0; i < frames; ++i) {
                const double time =
                    static_cast<double>(i) / effective.fps;
                const fs::path frame_path =
                    frames_dir / frame_filename(i + 1);
                FrameStats stats;
                std::string error;
                if (!render_frame(effective, precision, keys, time,
                                  trajectories, effective.draw_landing,
                                  frame_path, stats, error)) {
                    throw std::runtime_error(
                        "frame " + std::to_string(i + 1) + ": " + error);
                }
                if (stats.all_interior && effective.max_iterations == 0 &&
                    !warned_all_interior) {
                    std::cerr
                        << "warning: frame " << (i + 1)
                        << " has no escaping pixels at the automatic "
                           "iteration limit ("
                        << stats.iterations
                        << "); if the view is not intentionally inside the "
                           "set, increase --max-iter.\n";
                    warned_all_interior = true;
                }
                if (!effective.quiet &&
                    (i == 0 || (i + 1) % progress_step == 0 ||
                     i + 1 == frames)) {
                    std::cout << "frame " << (i + 1) << "/" << frames
                              << " t=" << format_number(time)
                              << "s precision="
                              << mandelbrot::precision_name(precision)
                              << " iterations=" << stats.iterations << " "
                              << (stats.used_cuda ? "CUDA " : "CPU ")
                              << format_number(stats.render_ms) << " ms\n";
                }
            }
        }

        const fs::path gif_path = output_dir / (effective.name + ".gif");
        const fs::path mp4_path = output_dir / (effective.name + ".mp4");
        std::vector<std::string> outputs;
        if (effective.format == "gif" || effective.format == "both") {
            std::string error;
            if (!compose(effective, frames_dir, frames, "gif", gif_path,
                         error)) {
                throw std::runtime_error("GIF composition: " + error);
            }
            outputs.push_back(gif_path.string());
        }
        if (effective.format == "mp4" || effective.format == "both") {
            std::string error;
            if (!compose(effective, frames_dir, frames, "mp4", mp4_path,
                         error)) {
                throw std::runtime_error("MP4 composition: " + error);
            }
            outputs.push_back(mp4_path.string());
        }

        for (const std::string& output : outputs) {
            std::cout << output << "\n";
        }
        if (effective.format == "frames") {
            std::cout << frames_dir.string() << "\n";
        }

        if (effective.clean_frames) {
            std::error_code clean_error;
            fs::remove_all(frames_dir, clean_error);
            if (clean_error) {
                throw std::runtime_error(
                    "cannot remove frames directory " +
                    frames_dir.string() + ": " + clean_error.message());
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
