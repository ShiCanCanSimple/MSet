#include <FL/Fl.H>
#include <FL/Fl_Double_Window.H>
#include <FL/Fl_Widget.H>
#include <FL/fl_ask.H>
#include <FL/fl_draw.H>

#include <mpfr.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mandelbrot_render.h"
#include "mandel_ray_infer.h"

namespace {

constexpr int kTitleBarHeight = 52;
constexpr double kMinScale = 1e-300;
constexpr double kMaxScale = 1e300;
constexpr double kZoomFactor = 1.2;
constexpr double kInitialHalfExtent = 3.0;
constexpr std::size_t kDetailPointLimit = 5;
constexpr int kMandelbrotMinIterations = 256;
constexpr int kMandelbrotMaxIterations = 4096;
constexpr double kMandelbrotIterationScale = 100.0;
constexpr double kMandelbrotIterationsPerZoom = 64.0;
// The view itself is kept in MPFR so panning and tick generation keep
// working far past double's absolute resolution.  This is wide enough for
// the existing 1e-300 zoom limit even for coordinates of order one.
constexpr mpfr_prec_t kViewPrecisionBits = 1280;

struct Point {
    double x = 0.0;
    double y = 0.0;
    std::string x_text;
    std::string y_text;
};

struct Trajectory {
    std::string name;
    std::vector<Point> points;
    std::vector<Point> land_points;
};

struct LoadReport {
    std::vector<Trajectory> trajectories;
    std::vector<std::string> warnings;
};

struct Rect {
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;

    bool contains(int px, int py) const {
        return px >= x && px < x + w && py >= y && py < y + h;
    }
};

class BigFloat {
public:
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

struct View {
    View()
        : center_x(kViewPrecisionBits), center_y(kViewPrecisionBits),
          scale(kViewPrecisionBits) {
        set(0.0, 0.0, 1.0);
    }

    View(double center_x_value, double center_y_value, double scale_value)
        : center_x(kViewPrecisionBits), center_y(kViewPrecisionBits),
          scale(kViewPrecisionBits) {
        set(center_x_value, center_y_value, scale_value);
    }

    void set(double center_x_value, double center_y_value, double scale_value) {
        mpfr_set_d(center_x.get(), center_x_value, MPFR_RNDN);
        mpfr_set_d(center_y.get(), center_y_value, MPFR_RNDN);
        mpfr_set_d(scale.get(), scale_value, MPFR_RNDN);
    }

    BigFloat center_x;
    BigFloat center_y;
    BigFloat scale;
};

struct WorldRect {
    WorldRect()
        : x_min(kViewPrecisionBits), x_max(kViewPrecisionBits),
          y_min(kViewPrecisionBits), y_max(kViewPrecisionBits) {}

    BigFloat x_min;
    BigFloat x_max;
    BigFloat y_min;
    BigFloat y_max;
};

struct Ticks {
    std::vector<BigFloat> values;
    BigFloat step;

    Ticks() : step(kViewPrecisionBits) {}
};

struct MandelbrotLayer {
    bool valid = false;
    int width = 0;
    int height = 0;
    std::vector<unsigned char> pixels;
    BigFloat left{kViewPrecisionBits};
    BigFloat right{kViewPrecisionBits};
    BigFloat top{kViewPrecisionBits};
    BigFloat bottom{kViewPrecisionBits};
    int max_iterations = 0;
    bool used_cuda = false;
    double render_ms = 0.0;
    mandelbrot::Precision precision = mandelbrot::Precision::Double;
};

// Decimal string with enough digits to round-trip the MPFR value at its
// current precision.  Used to hand full-precision rectangle coordinates to
// the renderer, whose public request deliberately stays free of MPFR types.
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

// General display formatting with a caller-chosen number of significant
// digits.  Used by the center panel and cursor readout, which must stay
// useful when the mouse/view resolution is far below double precision.
std::string format_mpfr_general(mpfr_srcptr value, int significant_digits) {
    char* text = nullptr;
    const int length = mpfr_asprintf(&text, "%.*Rg",
                                     std::max(1, significant_digits), value);
    if (length < 0 || text == nullptr) {
        return {};
    }
    std::string result(text);
    mpfr_free_str(text);
    return result;
}

Fl_Color window_background() {
    static const Fl_Color color = fl_rgb_color(15, 18, 26);
    return color;
}

Fl_Color title_background() {
    static const Fl_Color color = fl_rgb_color(24, 30, 43);
    return color;
}

Fl_Color plot_background() {
    static const Fl_Color color = fl_rgb_color(21, 26, 37);
    return color;
}

Fl_Color legend_background() {
    static const Fl_Color color = fl_rgb_color(27, 34, 49);
    return color;
}

Fl_Color info_background() {
    static const Fl_Color color = fl_rgb_color(30, 39, 56);
    return color;
}

Fl_Color border_color() {
    static const Fl_Color color = fl_rgb_color(58, 67, 88);
    return color;
}

Fl_Color grid_color() {
    static const Fl_Color color = fl_rgb_color(36, 44, 62);
    return color;
}

Fl_Color axis_color() {
    static const Fl_Color color = fl_rgb_color(79, 90, 114);
    return color;
}

Fl_Color text_color() {
    static const Fl_Color color = fl_rgb_color(232, 236, 244);
    return color;
}

Fl_Color muted_text_color() {
    static const Fl_Color color = fl_rgb_color(155, 165, 185);
    return color;
}

Fl_Color trajectory_color(std::size_t index) {
    static const unsigned char palette[][3] = {
        {102, 194, 255}, {255, 183, 77},  {126, 224, 138}, {255, 120, 120},
        {189, 147, 249}, {255, 220, 100}, {94, 227, 220},  {255, 145, 200},
        {173, 210, 120}, {200, 200, 255}, {255, 160, 100}, {120, 200, 180},
    };
    const std::size_t count = sizeof(palette) / sizeof(palette[0]);
    const unsigned char* color = palette[index % count];
    return fl_rgb_color(color[0], color[1], color[2]);
}

Fl_Color inferred_ray_color() {
    static const Fl_Color color = fl_rgb_color(255, 244, 176);
    return color;
}

Fl_Color inferred_landing_color() {
    static const Fl_Color color = fl_rgb_color(255, 92, 92);
    return color;
}

std::string trim(const std::string& text) {
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const std::size_t last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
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

std::string landpoint_trajectory_name(const std::string& filename) {
    static const std::string suffix_a = "_landpoin.csv";
    static const std::string suffix_b = "_landpoint.csv";
    const std::string lower = lower_ascii(filename);
    if (ends_with(lower, suffix_a)) {
        return filename.substr(0, filename.size() - suffix_a.size()) + ".csv";
    }
    if (ends_with(lower, suffix_b)) {
        return filename.substr(0, filename.size() - suffix_b.size()) + ".csv";
    }
    return {};
}

std::string path_key(const std::filesystem::path& path) {
    std::error_code ec;
    const std::filesystem::path absolute =
        std::filesystem::absolute(path, ec);
    if (ec) {
        return path.lexically_normal().string();
    }
    return absolute.lexically_normal().string();
}

std::filesystem::path sibling_landpoint_path(
    const std::filesystem::path& trajectory_path) {
    const std::string stem = trajectory_path.stem().string();
    const std::filesystem::path directory = trajectory_path.parent_path();
    const std::filesystem::path primary = directory / (stem + "_landpoin.csv");
    std::error_code ec;
    if (std::filesystem::is_regular_file(primary, ec) && !ec) {
        return primary;
    }
    const std::filesystem::path alternate =
        directory / (stem + "_landpoint.csv");
    if (std::filesystem::is_regular_file(alternate, ec) && !ec) {
        return alternate;
    }
    return {};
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

bool is_digit(char ch) {
    return ch >= '0' && ch <= '9';
}

bool parse_real(const std::string& raw, double& value, std::string& text) {
    text = trim(raw);
    if (text.empty()) {
        return false;
    }

    std::size_t index = 0;
    if (text[index] == '+' || text[index] == '-') {
        ++index;
    }
    std::size_t mantissa_digits = 0;
    while (index < text.size() && is_digit(text[index])) {
        ++index;
        ++mantissa_digits;
    }
    if (index < text.size() && text[index] == '.') {
        ++index;
        while (index < text.size() && is_digit(text[index])) {
            ++index;
            ++mantissa_digits;
        }
    }
    if (mantissa_digits == 0) {
        return false;
    }
    if (index < text.size() && (text[index] == 'e' || text[index] == 'E')) {
        ++index;
        if (index < text.size() && (text[index] == '+' || text[index] == '-')) {
            ++index;
        }
        std::size_t exponent_digits = 0;
        while (index < text.size() && is_digit(text[index])) {
            ++index;
            ++exponent_digits;
        }
        if (exponent_digits == 0) {
            return false;
        }
    }
    if (index != text.size()) {
        return false;
    }
    if (text[0] == '+') {
        text.erase(0, 1);
    }

    char* end = nullptr;
    const double parsed = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || !std::isfinite(parsed)) {
        return false;
    }
    value = parsed;
    return true;
}

std::size_t mantissa_digit_count(const std::string& text) {
    std::size_t digits = 0;
    for (char ch : text) {
        if (ch == 'e' || ch == 'E') {
            break;
        }
        if (is_digit(ch)) {
            ++digits;
        }
    }
    return digits;
}

mpfr_prec_t precision_for_decimal_digits(std::size_t digits) {
    constexpr long double kLog2Of10 = 3.32192809488736234787031942948939L;
    long double bits = static_cast<long double>(digits) * kLog2Of10 + 32.0L;
    if (bits < 64.0L) {
        bits = 64.0L;
    }
    if (bits > 1000000.0L) {
        bits = 1000000.0L;
    }
    return static_cast<mpfr_prec_t>(std::ceil(bits));
}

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

bool load_csv_file(const std::filesystem::path& path, Trajectory& trajectory,
                   std::string& error) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        error = "cannot open file";
        return false;
    }

    trajectory = Trajectory{};
    std::string line;
    bool header_found = false;
    int re_column = -1;
    int im_column = -1;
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
            error = "row " + std::to_string(line_number) + " has too few columns";
            return false;
        }

        Point point;
        if (!parse_real(fields[re_column], point.x, point.x_text) ||
            !parse_real(fields[im_column], point.y, point.y_text)) {
            error = "row " + std::to_string(line_number) +
                    " has a non-finite or non-numeric coordinate";
            return false;
        }
        trajectory.points.push_back(point);
    }

    if (!header_found) {
        error = "empty CSV file";
        return false;
    }
    if (trajectory.points.empty()) {
        error = "CSV file contains no data rows";
        return false;
    }
    trajectory.name = path.filename().string();
    return true;
}

LoadReport load_inputs(const std::vector<std::filesystem::path>& inputs) {
    LoadReport report;
    std::vector<std::filesystem::path> trajectory_files;
    std::vector<std::filesystem::path> land_files;
    std::set<std::string> seen_trajectory_files;
    std::set<std::string> seen_land_files;

    auto add_trajectory_file = [&](const std::filesystem::path& path) {
        const std::string key = path_key(path);
        if (seen_trajectory_files.insert(key).second) {
            trajectory_files.push_back(path);
        }
    };
    auto add_land_file = [&](const std::filesystem::path& path) {
        const std::string key = path_key(path);
        if (seen_land_files.insert(key).second) {
            land_files.push_back(path);
        }
    };

    for (const std::filesystem::path& input : inputs) {
        std::error_code ec;
        const std::filesystem::file_status status =
            std::filesystem::status(input, ec);
        if (ec) {
            report.warnings.push_back(input.string() + ": " + ec.message());
            continue;
        }
        if (!std::filesystem::exists(status)) {
            report.warnings.push_back(input.string() + ": path does not exist");
            continue;
        }

        if (std::filesystem::is_directory(status)) {
            std::error_code iter_ec;
            std::filesystem::directory_iterator it(input, iter_ec);
            if (iter_ec) {
                report.warnings.push_back(input.string() + ": " +
                                          iter_ec.message());
                continue;
            }

            std::vector<std::filesystem::path> local;
            const std::filesystem::directory_iterator end;
            for (; it != end; it.increment(iter_ec)) {
                if (iter_ec) {
                    report.warnings.push_back(input.string() + ": " +
                                              iter_ec.message());
                    break;
                }
                std::error_code entry_ec;
                if (!it->is_regular_file(entry_ec) || entry_ec) {
                    continue;
                }
                if (lower_ascii(it->path().extension().string()) != ".csv") {
                    continue;
                }
                local.push_back(it->path());
            }
            std::sort(local.begin(), local.end());
            if (local.empty()) {
                report.warnings.push_back(input.string() +
                                          ": no CSV files in directory");
            }
            for (const std::filesystem::path& path : local) {
                if (is_landpoint_name(path.filename().string())) {
                    add_land_file(path);
                } else {
                    add_trajectory_file(path);
                }
            }
        } else if (std::filesystem::is_regular_file(status)) {
            if (is_landpoint_name(input.filename().string())) {
                add_land_file(input);
            } else {
                add_trajectory_file(input);
            }
        } else {
            report.warnings.push_back(input.string() +
                                      ": not a regular file or directory");
        }
    }

    // If a trajectory CSV is given directly, automatically look for its
    // sibling landing-point CSV.
    const std::size_t trajectory_count = trajectory_files.size();
    for (std::size_t i = 0; i < trajectory_count; ++i) {
        const std::filesystem::path sibling =
            sibling_landpoint_path(trajectory_files[i]);
        if (!sibling.empty()) {
            add_land_file(sibling);
        }
    }

    // Conversely, if a landing-point CSV is given directly, also load its
    // trajectory CSV when it exists.
    const std::size_t land_count = land_files.size();
    for (std::size_t i = 0; i < land_count; ++i) {
        const std::filesystem::path& land_file = land_files[i];
        const std::string base_name =
            landpoint_trajectory_name(land_file.filename().string());
        if (base_name.empty()) {
            continue;
        }
        const std::filesystem::path expected =
            land_file.parent_path() / base_name;
        std::error_code ec;
        if (std::filesystem::is_regular_file(expected, ec) && !ec) {
            add_trajectory_file(expected);
        }
    }

    std::map<std::string, std::size_t> trajectory_index;
    for (const std::filesystem::path& file : trajectory_files) {
        Trajectory trajectory;
        std::string error;
        if (!load_csv_file(file, trajectory, error)) {
            report.warnings.push_back(file.string() + ": " + error);
            continue;
        }
        trajectory_index[path_key(file)] = report.trajectories.size();
        report.trajectories.push_back(std::move(trajectory));
    }

    for (const std::filesystem::path& file : land_files) {
        Trajectory landing;
        std::string error;
        if (!load_csv_file(file, landing, error)) {
            report.warnings.push_back(file.string() + ": " + error);
            continue;
        }
        const std::string base_name =
            landpoint_trajectory_name(file.filename().string());
        const std::filesystem::path expected =
            base_name.empty() ? file : file.parent_path() / base_name;
        const std::string key = path_key(expected);
        const auto found = trajectory_index.find(key);
        if (found != trajectory_index.end()) {
            std::vector<Point>& target =
                report.trajectories[found->second].land_points;
            target.insert(target.end(), landing.points.begin(),
                          landing.points.end());
        } else {
            Trajectory synthetic;
            synthetic.name =
                base_name.empty() ? landing.name : base_name;
            synthetic.land_points = std::move(landing.points);
            trajectory_index[key] = report.trajectories.size();
            report.trajectories.push_back(std::move(synthetic));
        }
    }
    return report;
}

struct NiceStep {
    int exponent = 0;
    int multiplier = 1;
};

NiceStep select_nice_step(double raw) {
    if (!(raw > 0.0) || !std::isfinite(raw)) {
        return NiceStep{};
    }
    const double exponent = std::floor(std::log10(raw));
    const double base = std::pow(10.0, exponent);
    const double fraction = raw / base;
    NiceStep selection;
    selection.exponent = static_cast<int>(exponent);
    if (fraction <= 1.0) {
        selection.multiplier = 1;
    } else if (fraction <= 2.0) {
        selection.multiplier = 2;
    } else if (fraction <= 5.0) {
        selection.multiplier = 5;
    } else {
        selection.multiplier = 1;
        ++selection.exponent;
    }
    return selection;
}

void make_nice_step(const NiceStep& selection, BigFloat& step) {
    BigFloat power(mpfr_get_prec(step.get()));
    mpfr_set_ui(power.get(), 10, MPFR_RNDN);
    if (selection.exponent >= 0) {
        mpfr_pow_ui(power.get(), power.get(),
                    static_cast<unsigned long>(selection.exponent),
                    MPFR_RNDN);
    } else {
        mpfr_pow_ui(power.get(), power.get(),
                    static_cast<unsigned long>(-selection.exponent),
                    MPFR_RNDN);
        mpfr_ui_div(power.get(), 1, power.get(), MPFR_RNDN);
    }
    mpfr_mul_ui(step.get(), power.get(),
                static_cast<unsigned long>(selection.multiplier), MPFR_RNDN);
}

Ticks make_ticks(const BigFloat& minimum, const BigFloat& maximum,
                 const BigFloat& step) {
    Ticks ticks;
    ticks.step = step;
    if (!mpfr_number_p(step.get()) || !mpfr_number_p(minimum.get()) ||
        !mpfr_number_p(maximum.get()) || mpfr_sgn(step.get()) <= 0 ||
        mpfr_cmp(minimum.get(), maximum.get()) > 0) {
        return ticks;
    }

    const mpfr_prec_t precision = mpfr_get_prec(minimum.get());
    BigFloat ratio(precision);
    BigFloat first(precision);
    mpfr_div(ratio.get(), minimum.get(), step.get(), MPFR_RNDN);
    mpfr_ceil(ratio.get(), ratio.get());
    mpfr_mul(first.get(), ratio.get(), step.get(), MPFR_RNDN);
    // Multiplication rounding could leave the first tick just below the
    // edge; advance it so every generated tick is inside the view.
    if (mpfr_cmp(first.get(), minimum.get()) < 0) {
        mpfr_add(first.get(), first.get(), step.get(), MPFR_RNDN);
    }
    mpfr_sub(ratio.get(), maximum.get(), first.get(), MPFR_RNDN);
    if (mpfr_sgn(ratio.get()) < 0) {
        return ticks;
    }
    mpfr_div(ratio.get(), ratio.get(), step.get(), MPFR_RNDN);
    mpfr_floor(ratio.get(), ratio.get());

    unsigned long last_index = 1023;
    if (mpfr_fits_ulong_p(ratio.get(), MPFR_RNDN)) {
        last_index = mpfr_get_ui(ratio.get(), MPFR_RNDN);
        if (last_index > 1023) {
            last_index = 1023;
        }
    }
    const std::size_t count = static_cast<std::size_t>(last_index) + 1;
    ticks.values.reserve(count);
    BigFloat value(precision);
    for (std::size_t i = 0; i < count; ++i) {
        mpfr_mul_ui(value.get(), step.get(), static_cast<unsigned long>(i),
                    MPFR_RNDN);
        mpfr_add(value.get(), first.get(), value.get(), MPFR_RNDN);
        ticks.values.push_back(value);
    }
    return ticks;
}

int mandelbrot_iterations_for_scale(double scale) {
    if (!(scale > 0.0) || !std::isfinite(scale)) {
        return kMandelbrotMinIterations;
    }
    const double zoom = std::max(1.0, scale / kMandelbrotIterationScale);
    const double iterations =
        static_cast<double>(kMandelbrotMinIterations) +
        kMandelbrotIterationsPerZoom * std::log2(zoom);
    if (!std::isfinite(iterations)) {
        return kMandelbrotMaxIterations;
    }
    return std::clamp(static_cast<int>(std::lround(iterations)),
                      kMandelbrotMinIterations, kMandelbrotMaxIterations);
}

void format_tick_label(const BigFloat& value, const BigFloat& center,
                       const BigFloat& step, char* buffer,
                       std::size_t size) {
    const mpfr_prec_t precision = mpfr_get_prec(value.get());
    BigFloat offset(precision);
    BigFloat tolerance(precision);
    mpfr_sub(offset.get(), value.get(), center.get(), MPFR_RNDN);
    mpfr_mul_d(tolerance.get(), step.get(), 1e-9, MPFR_RNDN);
    mpfr_abs(tolerance.get(), tolerance.get(), MPFR_RNDN);
    if (mpfr_cmpabs(offset.get(), tolerance.get()) < 0) {
        mpfr_set_zero(offset.get(), 0);
    }
    const double value_offset = mpfr_get_d(offset.get(), MPFR_RNDN);
    if (value_offset > 0.0) {
        std::snprintf(buffer, size, "+%.3g", value_offset);
    } else {
        std::snprintf(buffer, size, "%.3g", value_offset);
    }
}

std::string truncate_text(const std::string& text, int max_width) {
    if (max_width <= 0) {
        return {};
    }
    int tw = 0;
    int th = 0;
    fl_measure(text.c_str(), tw, th, 0);
    if (tw <= max_width) {
        return text;
    }

    std::string candidate = text;
    while (!candidate.empty()) {
        const std::string trial = candidate + "...";
        // fl_measure treats the incoming width as a wrap limit, so reset it
        // before every measurement to measure the full unwrapped string.
        tw = 0;
        th = 0;
        fl_measure(trial.c_str(), tw, th, 0);
        if (tw <= max_width) {
            return trial;
        }
        candidate.pop_back();
    }
    return "...";
}

bool clip_segment(double& x0, double& y0, double& x1, double& y1, double xmin,
                  double ymin, double xmax, double ymax) {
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

class TrajectoryViewer : public Fl_Widget {
public:
    TrajectoryViewer(int x, int y, int w, int h,
                     std::vector<Trajectory> trajectories)
        : Fl_Widget(x, y, w, h),
          trajectories_(std::move(trajectories)) {
        box(FL_NO_BOX);
        set_visible_focus();
        std::size_t max_digits = 0;
        for (const Trajectory& trajectory : trajectories_) {
            total_points_ += trajectory.points.size();
            total_land_points_ += trajectory.land_points.size();
            for (const Point& point : trajectory.points) {
                max_digits =
                    std::max(max_digits, mantissa_digit_count(point.x_text));
                max_digits =
                    std::max(max_digits, mantissa_digit_count(point.y_text));
            }
            for (const Point& point : trajectory.land_points) {
                max_digits =
                    std::max(max_digits, mantissa_digit_count(point.x_text));
                max_digits =
                    std::max(max_digits, mantissa_digit_count(point.y_text));
            }
        }
        shift_precision_bits_ = precision_for_decimal_digits(max_digits);
        reset_view();
    }

    void set_infer_options(const mandel_infer::InferOptions& options) {
        infer_options_ = options;
    }

    void set_initial_precision(mandelbrot::Precision precision) {
        precision_ = precision;
        mandelbrot_.valid = false;
    }

    int handle(int event) override {
        switch (event) {
        case FL_ENTER:
            return 1;

        case FL_LEAVE:
            mouse_x_ = -1;
            mouse_y_ = -1;
            hover_valid_ = false;
            redraw();
            return 1;

        case FL_MOVE:
            remember_mouse(Fl::event_x(), Fl::event_y());
            redraw();
            return 1;

        case FL_PUSH:
            if (Fl::event_button() == FL_LEFT_MOUSE) {
                const Rect plot = plot_rect();
                const int px = Fl::event_x();
                const int py = Fl::event_y();
                if (!plot.contains(px, py)) {
                    return 0;
                }
                remember_mouse(px, py);
                take_focus();
                if (Fl::event_clicks()) {
                    fit_view();
                    hover_valid_ = true;
                    update_hover(px, py);
                    redraw();
                    return 1;
                }
                dragging_ = true;
                last_x_ = px;
                last_y_ = py;
                redraw();
                return 1;
            }
            return 0;

        case FL_DRAG:
            if (dragging_ && view_scale_valid()) {
                const int px = Fl::event_x();
                const int py = Fl::event_y();
                const int dx = px - last_x_;
                const int dy = py - last_y_;
                last_x_ = px;
                last_y_ = py;

                pan_by_pixels(-static_cast<double>(dx),
                              static_cast<double>(dy));
                remember_mouse(px, py);
                redraw();
                return 1;
            }
            return 0;

        case FL_RELEASE:
            if (Fl::event_button() == FL_LEFT_MOUSE && dragging_) {
                dragging_ = false;
                remember_mouse(Fl::event_x(), Fl::event_y());
                redraw();
                return 1;
            }
            return 0;

        case FL_MOUSEWHEEL: {
            const Rect plot = plot_rect();
            const int px = Fl::event_x();
            const int py = Fl::event_y();
            if (!plot.contains(px, py)) {
                return 0;
            }
            const int wheel = Fl::event_dy();
            if (wheel != 0) {
                zoom_at(px, py,
                        std::pow(kZoomFactor, -static_cast<double>(wheel)));
                remember_mouse(px, py);
                redraw();
            }
            return 1;
        }

        case FL_KEYBOARD:
            return handle_key(Fl::event_key());

        case FL_FOCUS:
        case FL_UNFOCUS:
            return 1;

        default:
            return Fl_Widget::handle(event);
        }
    }

    void draw() override {
        const int width = w();
        const int height = h();
        fl_color(window_background());
        fl_rectf(0, 0, width, height);
        if (width <= 0 || height <= 0) {
            return;
        }

        draw_title_bar();
        const Rect plot = plot_rect();
        if (plot.w <= 0 || plot.h <= 0) {
            return;
        }

        fl_color(plot_background());
        fl_rectf(plot.x, plot.y, plot.w, plot.h);
        const std::size_t visible_points = count_visible_points(plot);
        fl_push_clip(plot.x, plot.y, plot.w, plot.h);
        if (show_mandelbrot_) {
            if (!mandelbrot_.valid) {
                recompute_mandelbrot();
            }
            draw_mandelbrot(plot);
        }
        draw_grid(plot);
        draw_trajectories(plot, visible_points);
        draw_inferred(plot);
        const int center_info_height = draw_center_info(plot);
        draw_origin_info(plot, center_info_height);
        draw_legend(plot);
        draw_inferred_info(plot);
        draw_detail_hint(plot, visible_points);
        fl_pop_clip();

        fl_color(border_color());
        fl_rect(plot.x - 1, plot.y - 1, plot.w + 2, plot.h + 2);
        draw_ticks(plot);
        draw_status(plot);
        draw_help_overlay(plot);
    }

private:
    Rect plot_rect() const {
        return Rect{84, 64, std::max(0, w() - 102), std::max(0, h() - 106)};
    }

    void remember_mouse(int px, int py) {
        mouse_x_ = px;
        mouse_y_ = py;
        update_hover(px, py);
    }

    void update_hover(int px, int py) {
        const Rect plot = plot_rect();
        if (mouse_x_ < 0 || mouse_y_ < 0 || !plot.contains(px, py) ||
            !view_scale_valid()) {
            hover_valid_ = false;
            return;
        }
        const double center_x = plot.x + plot.w * 0.5;
        const double center_y = plot.y + plot.h * 0.5;
        BigFloat world_x(kViewPrecisionBits);
        BigFloat world_y(kViewPrecisionBits);
        BigFloat offset(kViewPrecisionBits);
        mpfr_set_d(offset.get(), px - center_x, MPFR_RNDN);
        mpfr_div(offset.get(), offset.get(), view_.scale.get(), MPFR_RNDN);
        mpfr_add(world_x.get(), view_.center_x.get(), offset.get(),
                 MPFR_RNDN);
        mpfr_set_d(offset.get(), center_y - py, MPFR_RNDN);
        mpfr_div(offset.get(), offset.get(), view_.scale.get(), MPFR_RNDN);
        mpfr_add(world_y.get(), view_.center_y.get(), offset.get(),
                 MPFR_RNDN);
        hover_x_ = world_x;
        hover_y_ = world_y;
        hover_valid_ = mpfr_number_p(hover_x_.get()) &&
                       mpfr_number_p(hover_y_.get());
    }

    bool view_scale_valid() const {
        return mpfr_number_p(view_.scale.get()) &&
               mpfr_sgn(view_.scale.get()) > 0;
    }

    int view_display_digits(int max_digits) const {
        int digits = 17;
        const double scale_value =
            mpfr_get_d(view_.scale.get(), MPFR_RNDN);
        if (std::isfinite(scale_value) && scale_value > 0.0) {
            const double needed =
                std::ceil(std::log10(scale_value)) + 3.0;
            if (needed > digits) {
                digits = std::min(max_digits, static_cast<int>(needed));
            }
        }
        return digits;
    }

    double screen_x(const BigFloat& world_x, const Rect& plot) const {
        BigFloat offset(kViewPrecisionBits);
        mpfr_sub(offset.get(), world_x.get(), view_.center_x.get(),
                 MPFR_RNDN);
        mpfr_mul(offset.get(), offset.get(), view_.scale.get(), MPFR_RNDN);
        return plot.x + plot.w * 0.5 +
               mpfr_get_d(offset.get(), MPFR_RNDN);
    }

    double screen_x(double world_x, const Rect& plot) const {
        BigFloat value(kViewPrecisionBits);
        mpfr_set_d(value.get(), world_x, MPFR_RNDN);
        return screen_x(value, plot);
    }

    double screen_y(const BigFloat& world_y, const Rect& plot) const {
        BigFloat offset(kViewPrecisionBits);
        mpfr_sub(offset.get(), view_.center_y.get(), world_y.get(),
                 MPFR_RNDN);
        mpfr_mul(offset.get(), offset.get(), view_.scale.get(), MPFR_RNDN);
        return plot.y + plot.h * 0.5 +
               mpfr_get_d(offset.get(), MPFR_RNDN);
    }

    double screen_y(double world_y, const Rect& plot) const {
        BigFloat value(kViewPrecisionBits);
        mpfr_set_d(value.get(), world_y, MPFR_RNDN);
        return screen_y(value, plot);
    }

    bool visible_world_rect_big(const Rect& plot, WorldRect& rect) const {
        if (!view_scale_valid() || plot.w <= 0 || plot.h <= 0) {
            return false;
        }
        BigFloat half_width(kViewPrecisionBits);
        BigFloat half_height(kViewPrecisionBits);
        mpfr_set_d(half_width.get(), plot.w * 0.5, MPFR_RNDN);
        mpfr_div(half_width.get(), half_width.get(), view_.scale.get(),
                 MPFR_RNDN);
        mpfr_set_d(half_height.get(), plot.h * 0.5, MPFR_RNDN);
        mpfr_div(half_height.get(), half_height.get(), view_.scale.get(),
                 MPFR_RNDN);
        mpfr_sub(rect.x_min.get(), view_.center_x.get(), half_width.get(),
                 MPFR_RNDN);
        mpfr_add(rect.x_max.get(), view_.center_x.get(), half_width.get(),
                 MPFR_RNDN);
        mpfr_sub(rect.y_min.get(), view_.center_y.get(), half_height.get(),
                 MPFR_RNDN);
        mpfr_add(rect.y_max.get(), view_.center_y.get(), half_height.get(),
                 MPFR_RNDN);
        return mpfr_number_p(rect.x_min.get()) &&
               mpfr_number_p(rect.x_max.get()) &&
               mpfr_number_p(rect.y_min.get()) &&
               mpfr_number_p(rect.y_max.get());
    }

    bool visible_world_rect(const Rect& plot, double& x0, double& x1,
                            double& y0, double& y1) const {
        WorldRect rect;
        if (!visible_world_rect_big(plot, rect)) {
            return false;
        }
        x0 = mpfr_get_d(rect.x_min.get(), MPFR_RNDN);
        x1 = mpfr_get_d(rect.x_max.get(), MPFR_RNDN);
        y0 = mpfr_get_d(rect.y_min.get(), MPFR_RNDN);
        y1 = mpfr_get_d(rect.y_max.get(), MPFR_RNDN);
        return std::isfinite(x0) && std::isfinite(x1) &&
               std::isfinite(y0) && std::isfinite(y1);
    }

    void cycle_precision(int direction) {
        const mandelbrot::Precision next =
            direction < 0 ? mandelbrot::previous_precision(precision_)
                          : mandelbrot::next_precision(precision_);
        if (next == precision_) {
            return;
        }
        precision_ = next;
        // The cached image was computed with the old precision.
        mandelbrot_.valid = false;
        if (show_mandelbrot_) {
            recompute_mandelbrot();
        }
        update_hover(mouse_x_, mouse_y_);
        redraw();
    }

    bool recompute_mandelbrot() {
        const Rect plot = plot_rect();
        WorldRect relative;
        if (!visible_world_rect_big(plot, relative)) {
            mandelbrot_.valid = false;
            return false;
        }

        mandelbrot::RenderRequest request;
        request.width = plot.w;
        request.height = plot.h;
        request.precision = precision_;
        // Trajectory coordinates are relative to the selected endpoint after
        // C, while the Mandelbrot set always lives in the original absolute
        // coordinate system.  Recover those absolute coordinates before
        // sampling the escape field.  Everything here stays in MPFR until
        // the request fields are filled.
        BigFloat origin_x(kViewPrecisionBits);
        BigFloat origin_y(kViewPrecisionBits);
        if (origin_set_) {
            if (mpfr_set_str(origin_x.get(), origin_x_text_.c_str(), 10,
                             MPFR_RNDN) != 0) {
                mpfr_set_d(origin_x.get(), origin_offset_x_, MPFR_RNDN);
            }
            if (mpfr_set_str(origin_y.get(), origin_y_text_.c_str(), 10,
                             MPFR_RNDN) != 0) {
                mpfr_set_d(origin_y.get(), origin_offset_y_, MPFR_RNDN);
            }
        } else {
            mpfr_set_ui(origin_x.get(), 0, MPFR_RNDN);
            mpfr_set_ui(origin_y.get(), 0, MPFR_RNDN);
        }

        BigFloat absolute_left(kViewPrecisionBits);
        BigFloat absolute_top(kViewPrecisionBits);
        BigFloat span_x(kViewPrecisionBits);
        BigFloat span_y(kViewPrecisionBits);
        BigFloat column_step(kViewPrecisionBits);
        BigFloat row_step(kViewPrecisionBits);
        mpfr_add(absolute_left.get(), origin_x.get(), relative.x_min.get(),
                 MPFR_RNDN);
        mpfr_add(absolute_top.get(), origin_y.get(), relative.y_max.get(),
                 MPFR_RNDN);
        mpfr_sub(span_x.get(), relative.x_max.get(), relative.x_min.get(),
                 MPFR_RNDN);
        mpfr_sub(span_y.get(), relative.y_max.get(), relative.y_min.get(),
                 MPFR_RNDN);
        mpfr_div_ui(column_step.get(), span_x.get(),
                    static_cast<unsigned long>(plot.w), MPFR_RNDN);
        mpfr_div_ui(row_step.get(), span_y.get(),
                    static_cast<unsigned long>(plot.h), MPFR_RNDN);

        request.left = mpfr_get_d(absolute_left.get(), MPFR_RNDN);
        request.top = mpfr_get_d(absolute_top.get(), MPFR_RNDN);
        request.pixel_width =
            mpfr_get_d(column_step.get(), MPFR_RNDN);
        request.pixel_height =
            mpfr_get_d(row_step.get(), MPFR_RNDN);
        request.max_iterations = mandelbrot_iterations_for_scale(
            mpfr_get_d(view_.scale.get(), MPFR_RNDN));

        if (mandelbrot::precision_is_arbitrary(precision_)) {
            const mpfr_prec_t precision =
                static_cast<mpfr_prec_t>(
                    mandelbrot::precision_bits(precision_));
            BigFloat relative_left(precision);
            BigFloat relative_right(precision);
            BigFloat relative_bottom(precision);
            BigFloat relative_top(precision);
            BigFloat origin_left(precision);
            BigFloat origin_top(precision);
            BigFloat absolute_left(precision);
            BigFloat absolute_top(precision);
            BigFloat column_step(precision);
            BigFloat row_step(precision);
            BigFloat span(precision);
            mpfr_set(relative_left.get(), relative.x_min.get(), MPFR_RNDN);
            mpfr_set(relative_right.get(), relative.x_max.get(), MPFR_RNDN);
            mpfr_set(relative_bottom.get(), relative.y_min.get(), MPFR_RNDN);
            mpfr_set(relative_top.get(), relative.y_max.get(), MPFR_RNDN);
            mpfr_set(origin_left.get(), origin_x.get(), MPFR_RNDN);
            mpfr_set(origin_top.get(), origin_y.get(), MPFR_RNDN);
            mpfr_add(absolute_left.get(), origin_left.get(),
                     relative_left.get(), MPFR_RNDN);
            mpfr_add(absolute_top.get(), origin_top.get(),
                     relative_top.get(), MPFR_RNDN);
            mpfr_sub(span.get(), relative_right.get(),
                     relative_left.get(), MPFR_RNDN);
            mpfr_div_ui(column_step.get(), span.get(),
                        static_cast<unsigned long>(plot.w), MPFR_RNDN);
            mpfr_sub(span.get(), relative_top.get(),
                     relative_bottom.get(), MPFR_RNDN);
            mpfr_div_ui(row_step.get(), span.get(),
                        static_cast<unsigned long>(plot.h), MPFR_RNDN);

            request.left_text = format_mpfr_decimal(absolute_left.get());
            request.top_text = format_mpfr_decimal(absolute_top.get());
            request.pixel_width_text =
                format_mpfr_decimal(column_step.get());
            request.pixel_height_text =
                format_mpfr_decimal(row_step.get());
        }

        const auto started = std::chrono::steady_clock::now();
        const mandelbrot::EscapeField field =
            mandelbrot::compute_escape(request);
        std::vector<unsigned char> pixels = mandelbrot::grayscale(field);
        const auto finished = std::chrono::steady_clock::now();

        if (pixels.size() !=
            static_cast<std::size_t>(plot.w) *
                static_cast<std::size_t>(plot.h)) {
            mandelbrot_.valid = false;
            return false;
        }

        mandelbrot_.valid = true;
        mandelbrot_.width = plot.w;
        mandelbrot_.height = plot.h;
        mandelbrot_.pixels = std::move(pixels);
        mandelbrot_.left = relative.x_min;
        mandelbrot_.right = relative.x_max;
        mandelbrot_.top = relative.y_max;
        mandelbrot_.bottom = relative.y_min;
        mandelbrot_.max_iterations = request.max_iterations;
        mandelbrot_.used_cuda = field.used_cuda;
        mandelbrot_.precision = precision_;
        mandelbrot_.render_ms =
            std::chrono::duration<double, std::milli>(finished - started)
                .count();
        return true;
    }

    void draw_mandelbrot(const Rect& plot) {
        if (!mandelbrot_.valid || mandelbrot_.pixels.empty() ||
            mandelbrot_.width <= 0 || mandelbrot_.height <= 0) {
            return;
        }

        const double target_left = screen_x(mandelbrot_.left, plot);
        const double target_right = screen_x(mandelbrot_.right, plot);
        const double target_top = screen_y(mandelbrot_.top, plot);
        const double target_bottom = screen_y(mandelbrot_.bottom, plot);
        const double target_width = target_right - target_left;
        const double target_height = target_bottom - target_top;
        if (!std::isfinite(target_left) || !std::isfinite(target_top) ||
            !std::isfinite(target_width) || !std::isfinite(target_height) ||
            !(target_width > 0.0) || !(target_height > 0.0)) {
            return;
        }

        // Find the screen pixels whose centers are covered by the cached
        // image.  The image itself is sampled, never recomputed here, so zoom
        // and pan only scale/translate it.
        const double first_x =
            std::max(static_cast<double>(plot.x),
                     std::ceil(target_left - 0.5));
        const double end_x =
            std::min(static_cast<double>(plot.x + plot.w),
                     std::ceil(target_left + target_width - 0.5));
        const double first_y =
            std::max(static_cast<double>(plot.y),
                     std::ceil(target_top - 0.5));
        const double end_y =
            std::min(static_cast<double>(plot.y + plot.h),
                     std::ceil(target_top + target_height - 0.5));
        if (!(first_x < end_x) || !(first_y < end_y)) {
            return;
        }

        const int x0 = static_cast<int>(first_x);
        const int y0 = static_cast<int>(first_y);
        const int width = static_cast<int>(end_x) - x0;
        const int height = static_cast<int>(end_y) - y0;
        if (width <= 0 || height <= 0) {
            return;
        }

        scaled_gray_.resize(static_cast<std::size_t>(width) *
                            static_cast<std::size_t>(height));
        for (int row = 0; row < height; ++row) {
            const int py = y0 + row;
            const double v =
                (static_cast<double>(py) + 0.5 - target_top) / target_height;
            int source_y = -1;
            if (v >= 0.0 && v < 1.0) {
                source_y = std::clamp(
                    static_cast<int>(v * mandelbrot_.height), 0,
                    mandelbrot_.height - 1);
            }
            unsigned char* destination =
                scaled_gray_.data() +
                static_cast<std::size_t>(row) *
                    static_cast<std::size_t>(width);
            if (source_y < 0) {
                std::fill(destination, destination + width, 0);
                continue;
            }
            const unsigned char* source =
                mandelbrot_.pixels.data() +
                static_cast<std::size_t>(source_y) *
                    static_cast<std::size_t>(mandelbrot_.width);
            for (int column = 0; column < width; ++column) {
                const int px = x0 + column;
                const double u =
                    (static_cast<double>(px) + 0.5 - target_left) /
                    target_width;
                if (u >= 0.0 && u < 1.0) {
                    const int source_x = std::clamp(
                        static_cast<int>(u * mandelbrot_.width), 0,
                        mandelbrot_.width - 1);
                    destination[column] = source[source_x];
                } else {
                    destination[column] = 0;
                }
            }
        }

        fl_draw_image(scaled_gray_.data(), x0, y0, width, height, 1, width);
    }

    void reset_view() {
        const Rect plot = plot_rect();
        double scale = 1.0;
        if (plot.w > 0 && plot.h > 0) {
            scale = std::min(plot.w / (2.0 * kInitialHalfExtent),
                             plot.h / (2.0 * kInitialHalfExtent));
        }
        view_ = View{0.0, 0.0, std::clamp(scale, kMinScale, kMaxScale)};
        hover_valid_ = false;
    }

    void fit_view() {
        bool any = false;
        double min_x = 0.0;
        double max_x = 0.0;
        double min_y = 0.0;
        double max_y = 0.0;

        for (const Trajectory& trajectory : trajectories_) {
            for (const Point& point : trajectory.points) {
                if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
                    continue;
                }
                if (!any) {
                    any = true;
                    min_x = max_x = point.x;
                    min_y = max_y = point.y;
                } else {
                    min_x = std::min(min_x, point.x);
                    max_x = std::max(max_x, point.x);
                    min_y = std::min(min_y, point.y);
                    max_y = std::max(max_y, point.y);
                }
            }
            for (const Point& point : trajectory.land_points) {
                if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
                    continue;
                }
                if (!any) {
                    any = true;
                    min_x = max_x = point.x;
                    min_y = max_y = point.y;
                } else {
                    min_x = std::min(min_x, point.x);
                    max_x = std::max(max_x, point.x);
                    min_y = std::min(min_y, point.y);
                    max_y = std::max(max_y, point.y);
                }
            }
        }

        if (!any) {
            view_ = View{};
            return;
        }

        const double span_x = max_x - min_x;
        const double span_y = max_y - min_y;
        if (!std::isfinite(span_x) || !std::isfinite(span_y)) {
            view_ = View{0.0, 0.0, 1.0};
            return;
        }

        const double max_span = std::max(span_x, span_y);
        const double margin = max_span > 0.0 ? max_span * 0.08 : 1.0;
        min_x -= margin;
        max_x += margin;
        min_y -= margin;
        max_y += margin;

        const double width = max_x - min_x;
        const double height = max_y - min_y;
        const Rect plot = plot_rect();
        if (!(width > 0.0) || !(height > 0.0) ||
            !std::isfinite(width) || !std::isfinite(height) ||
            plot.w <= 0 || plot.h <= 0) {
            view_ = View{0.0, 0.0, 1.0};
            return;
        }

        const double center_x = min_x + width * 0.5;
        const double center_y = min_y + height * 0.5;
        double scale = std::min(plot.w / width, plot.h / height);
        if (!(scale > 0.0) || !std::isfinite(scale)) {
            scale = 1.0;
        }
        view_.set(center_x, center_y, std::clamp(scale, kMinScale, kMaxScale));
        hover_valid_ = false;
    }

    bool set_origin_to_nearest_endpoint() {
        if (trajectories_.empty()) {
            return false;
        }

        const mpfr_prec_t precision = shift_precision_bits_;
        BigFloat current_origin_x(precision);
        BigFloat current_origin_y(precision);
        if (origin_set_) {
            if (mpfr_set_str(current_origin_x.get(), origin_x_text_.c_str(), 10,
                             MPFR_RNDN) != 0 ||
                mpfr_set_str(current_origin_y.get(), origin_y_text_.c_str(), 10,
                             MPFR_RNDN) != 0) {
                return false;
            }
        } else {
            mpfr_set_ui(current_origin_x.get(), 0, MPFR_RNDN);
            mpfr_set_ui(current_origin_y.get(), 0, MPFR_RNDN);
        }

        BigFloat view_center_x(precision);
        BigFloat view_center_y(precision);
        mpfr_set(view_center_x.get(), view_.center_x.get(), MPFR_RNDN);
        mpfr_set(view_center_y.get(), view_.center_y.get(), MPFR_RNDN);

        BigFloat endpoint_x(precision);
        BigFloat endpoint_y(precision);
        BigFloat dx(precision);
        BigFloat dy(precision);
        BigFloat distance(precision);
        BigFloat best_distance(precision);
        bool found = false;
        std::size_t best = 0;
        for (std::size_t i = 0; i < trajectories_.size(); ++i) {
            if (trajectories_[i].points.empty()) {
                continue;
            }
            const Point& endpoint = trajectories_[i].points.back();
            if (mpfr_set_str(endpoint_x.get(), endpoint.x_text.c_str(), 10,
                             MPFR_RNDN) != 0 ||
                mpfr_set_str(endpoint_y.get(), endpoint.y_text.c_str(), 10,
                             MPFR_RNDN) != 0) {
                continue;
            }
            mpfr_sub(dx.get(), endpoint_x.get(), current_origin_x.get(),
                     MPFR_RNDN);
            mpfr_sub(dx.get(), dx.get(), view_center_x.get(), MPFR_RNDN);
            mpfr_sub(dy.get(), endpoint_y.get(), current_origin_y.get(),
                     MPFR_RNDN);
            mpfr_sub(dy.get(), dy.get(), view_center_y.get(), MPFR_RNDN);
            mpfr_sqr(dx.get(), dx.get(), MPFR_RNDN);
            mpfr_sqr(dy.get(), dy.get(), MPFR_RNDN);
            mpfr_add(distance.get(), dx.get(), dy.get(), MPFR_RNDN);
            if (!found || mpfr_cmp(distance.get(), best_distance.get()) < 0) {
                found = true;
                best = i;
                mpfr_set(best_distance.get(), distance.get(), MPFR_RNDN);
            }
        }
        if (!found) {
            return false;
        }

        const Point& new_origin = trajectories_[best].points.back();
        const std::string new_origin_x = new_origin.x_text;
        const std::string new_origin_y = new_origin.y_text;
        if (mpfr_set_str(current_origin_x.get(), new_origin_x.c_str(), 10,
                         MPFR_RNDN) != 0 ||
            mpfr_set_str(current_origin_y.get(), new_origin_y.c_str(), 10,
                         MPFR_RNDN) != 0) {
            return false;
        }

        std::vector<std::pair<double, double>> relative;
        relative.reserve(total_points_ + total_land_points_);
        auto append_relative = [&](const std::vector<Point>& points) {
            for (const Point& point : points) {
                if (mpfr_set_str(endpoint_x.get(), point.x_text.c_str(), 10,
                                 MPFR_RNDN) != 0 ||
                    mpfr_set_str(endpoint_y.get(), point.y_text.c_str(), 10,
                                 MPFR_RNDN) != 0) {
                    return false;
                }
                mpfr_sub(dx.get(), endpoint_x.get(), current_origin_x.get(),
                         MPFR_RNDN);
                mpfr_sub(dy.get(), endpoint_y.get(), current_origin_y.get(),
                         MPFR_RNDN);
                const double relative_x = mpfr_get_d(dx.get(), MPFR_RNDN);
                const double relative_y = mpfr_get_d(dy.get(), MPFR_RNDN);
                if (!std::isfinite(relative_x) ||
                    !std::isfinite(relative_y)) {
                    return false;
                }
                relative.emplace_back(relative_x, relative_y);
            }
            return true;
        };
        for (const Trajectory& trajectory : trajectories_) {
            if (!append_relative(trajectory.points) ||
                !append_relative(trajectory.land_points)) {
                return false;
            }
        }
        if (relative.size() != total_points_ + total_land_points_) {
            return false;
        }

        std::size_t index = 0;
        for (Trajectory& trajectory : trajectories_) {
            for (Point& point : trajectory.points) {
                point.x = relative[index].first;
                point.y = relative[index].second;
                ++index;
            }
            for (Point& point : trajectory.land_points) {
                point.x = relative[index].first;
                point.y = relative[index].second;
                ++index;
            }
        }
        origin_set_ = true;
        origin_name_ = trajectories_[best].name;
        origin_x_text_ = new_origin_x;
        origin_y_text_ = new_origin_y;
        origin_offset_x_ = mpfr_get_d(current_origin_x.get(), MPFR_RNDN);
        origin_offset_y_ = mpfr_get_d(current_origin_y.get(), MPFR_RNDN);
        mpfr_set_ui(view_.center_x.get(), 0, MPFR_RNDN);
        mpfr_set_ui(view_.center_y.get(), 0, MPFR_RNDN);
        hover_valid_ = false;
        return true;
    }

    // Widen the view just enough to show world point (x, y) together with
    // the current view.  The point is kept inside with a margin so that the
    // inferred landing marker is not clipped by the border.
    bool include_world_point(double x, double y) {
        const Rect plot = plot_rect();
        if (plot.w <= 0 || plot.h <= 0 || !std::isfinite(x) ||
            !std::isfinite(y)) {
            return false;
        }
        WorldRect rect;
        if (!visible_world_rect_big(plot, rect)) {
            return false;
        }
        BigFloat point_x(kViewPrecisionBits);
        BigFloat point_y(kViewPrecisionBits);
        mpfr_set_d(point_x.get(), x, MPFR_RNDN);
        mpfr_set_d(point_y.get(), y, MPFR_RNDN);
        if (mpfr_cmp(point_x.get(), rect.x_min.get()) >= 0 &&
            mpfr_cmp(point_x.get(), rect.x_max.get()) <= 0 &&
            mpfr_cmp(point_y.get(), rect.y_min.get()) >= 0 &&
            mpfr_cmp(point_y.get(), rect.y_max.get()) <= 0) {
            return true;
        }

        BigFloat margin_x(kViewPrecisionBits);
        BigFloat margin_y(kViewPrecisionBits);
        BigFloat new_x_min(kViewPrecisionBits);
        BigFloat new_x_max(kViewPrecisionBits);
        BigFloat new_y_min(kViewPrecisionBits);
        BigFloat new_y_max(kViewPrecisionBits);
        BigFloat candidate(kViewPrecisionBits);
        mpfr_sub(margin_x.get(), rect.x_max.get(), rect.x_min.get(),
                 MPFR_RNDN);
        mpfr_mul_d(margin_x.get(), margin_x.get(), 0.08, MPFR_RNDN);
        mpfr_sub(margin_y.get(), rect.y_max.get(), rect.y_min.get(),
                 MPFR_RNDN);
        mpfr_mul_d(margin_y.get(), margin_y.get(), 0.08, MPFR_RNDN);

        mpfr_sub(candidate.get(), point_x.get(), margin_x.get(), MPFR_RNDN);
        mpfr_min(new_x_min.get(), rect.x_min.get(), candidate.get(),
                 MPFR_RNDN);
        mpfr_add(candidate.get(), point_x.get(), margin_x.get(), MPFR_RNDN);
        mpfr_max(new_x_max.get(), rect.x_max.get(), candidate.get(),
                 MPFR_RNDN);
        mpfr_sub(candidate.get(), point_y.get(), margin_y.get(), MPFR_RNDN);
        mpfr_min(new_y_min.get(), rect.y_min.get(), candidate.get(),
                 MPFR_RNDN);
        mpfr_add(candidate.get(), point_y.get(), margin_y.get(), MPFR_RNDN);
        mpfr_max(new_y_max.get(), rect.y_max.get(), candidate.get(),
                 MPFR_RNDN);

        BigFloat span_x(kViewPrecisionBits);
        BigFloat span_y(kViewPrecisionBits);
        mpfr_sub(span_x.get(), new_x_max.get(), new_x_min.get(), MPFR_RNDN);
        mpfr_sub(span_y.get(), new_y_max.get(), new_y_min.get(), MPFR_RNDN);
        if (mpfr_sgn(span_x.get()) <= 0 || mpfr_sgn(span_y.get()) <= 0) {
            return false;
        }
        BigFloat scale_x(kViewPrecisionBits);
        BigFloat scale_y(kViewPrecisionBits);
        BigFloat scale(kViewPrecisionBits);
        mpfr_set_ui(scale_x.get(), static_cast<unsigned long>(plot.w),
                    MPFR_RNDN);
        mpfr_div(scale_x.get(), scale_x.get(), span_x.get(), MPFR_RNDN);
        mpfr_set_ui(scale_y.get(), static_cast<unsigned long>(plot.h),
                    MPFR_RNDN);
        mpfr_div(scale_y.get(), scale_y.get(), span_y.get(), MPFR_RNDN);
        mpfr_min(scale.get(), scale_x.get(), scale_y.get(), MPFR_RNDN);
        if (mpfr_cmp_d(scale.get(), kMinScale) < 0) {
            mpfr_set_d(scale.get(), kMinScale, MPFR_RNDN);
        } else if (mpfr_cmp_d(scale.get(), kMaxScale) > 0) {
            mpfr_set_d(scale.get(), kMaxScale, MPFR_RNDN);
        }
        if (!mpfr_number_p(scale.get()) || mpfr_sgn(scale.get()) <= 0) {
            return false;
        }
        BigFloat center_x(kViewPrecisionBits);
        BigFloat center_y(kViewPrecisionBits);
        mpfr_add(center_x.get(), new_x_min.get(), new_x_max.get(),
                 MPFR_RNDN);
        mpfr_div_2ui(center_x.get(), center_x.get(), 1, MPFR_RNDN);
        mpfr_add(center_y.get(), new_y_min.get(), new_y_max.get(),
                 MPFR_RNDN);
        mpfr_div_2ui(center_y.get(), center_y.get(), 1, MPFR_RNDN);
        if (!mpfr_number_p(center_x.get()) ||
            !mpfr_number_p(center_y.get())) {
            return false;
        }
        view_.center_x = center_x;
        view_.center_y = center_y;
        view_.scale = scale;
        hover_valid_ = false;
        recompute_mandelbrot();
        return true;
    }

    void zoom_at(int px, int py, double factor) {
        if (!(factor > 0.0) || !std::isfinite(factor) ||
            !view_scale_valid()) {
            return;
        }

        const Rect plot = plot_rect();
        const double center_x = plot.x + plot.w * 0.5;
        const double center_y = plot.y + plot.h * 0.5;
        BigFloat offset(kViewPrecisionBits);
        BigFloat world_x(kViewPrecisionBits);
        BigFloat world_y(kViewPrecisionBits);
        BigFloat new_scale(kViewPrecisionBits);
        mpfr_set_d(offset.get(), px - center_x, MPFR_RNDN);
        mpfr_div(offset.get(), offset.get(), view_.scale.get(), MPFR_RNDN);
        mpfr_add(world_x.get(), view_.center_x.get(), offset.get(),
                 MPFR_RNDN);
        mpfr_set_d(offset.get(), center_y - py, MPFR_RNDN);
        mpfr_div(offset.get(), offset.get(), view_.scale.get(), MPFR_RNDN);
        mpfr_add(world_y.get(), view_.center_y.get(), offset.get(),
                 MPFR_RNDN);

        mpfr_mul_d(new_scale.get(), view_.scale.get(), factor, MPFR_RNDN);
        if (!mpfr_number_p(new_scale.get())) {
            mpfr_set_d(new_scale.get(), factor > 1.0 ? kMaxScale : kMinScale,
                       MPFR_RNDN);
        }
        if (mpfr_cmp_d(new_scale.get(), kMinScale) < 0) {
            mpfr_set_d(new_scale.get(), kMinScale, MPFR_RNDN);
        } else if (mpfr_cmp_d(new_scale.get(), kMaxScale) > 0) {
            mpfr_set_d(new_scale.get(), kMaxScale, MPFR_RNDN);
        }
        if (!mpfr_number_p(new_scale.get()) ||
            mpfr_sgn(new_scale.get()) <= 0) {
            return;
        }

        BigFloat new_center_x(kViewPrecisionBits);
        BigFloat new_center_y(kViewPrecisionBits);
        mpfr_set_d(offset.get(), px - center_x, MPFR_RNDN);
        mpfr_div(offset.get(), offset.get(), new_scale.get(), MPFR_RNDN);
        mpfr_sub(new_center_x.get(), world_x.get(), offset.get(),
                 MPFR_RNDN);
        mpfr_set_d(offset.get(), center_y - py, MPFR_RNDN);
        mpfr_div(offset.get(), offset.get(), new_scale.get(), MPFR_RNDN);
        mpfr_sub(new_center_y.get(), world_y.get(), offset.get(),
                 MPFR_RNDN);
        if (!mpfr_number_p(new_center_x.get()) ||
            !mpfr_number_p(new_center_y.get())) {
            return;
        }
        view_.center_x = new_center_x;
        view_.center_y = new_center_y;
        view_.scale = new_scale;
    }

    // Move the view by a number of screen pixels.
    void pan_by_pixels(double dx, double dy) {
        if (!view_scale_valid()) {
            return;
        }
        BigFloat delta(kViewPrecisionBits);
        BigFloat new_center_x(kViewPrecisionBits);
        BigFloat new_center_y(kViewPrecisionBits);
        mpfr_set_d(delta.get(), dx, MPFR_RNDN);
        mpfr_div(delta.get(), delta.get(), view_.scale.get(), MPFR_RNDN);
        mpfr_add(new_center_x.get(), view_.center_x.get(), delta.get(),
                 MPFR_RNDN);
        mpfr_set_d(delta.get(), dy, MPFR_RNDN);
        mpfr_div(delta.get(), delta.get(), view_.scale.get(), MPFR_RNDN);
        mpfr_add(new_center_y.get(), view_.center_y.get(), delta.get(),
                 MPFR_RNDN);
        if (mpfr_number_p(new_center_x.get()) &&
            mpfr_number_p(new_center_y.get())) {
            view_.center_x = new_center_x;
            view_.center_y = new_center_y;
        }
    }

    void run_inference(std::uint64_t exact_period, bool shortest_binary) {
        const Rect plot = plot_rect();
        double x_min = 0.0;
        double x_max = 0.0;
        double y_min = 0.0;
        double y_max = 0.0;
        if (!visible_world_rect(plot, x_min, x_max, y_min, y_max)) {
            std::cout << "[infer] the current view has no valid world "
                         "rectangle\n";
            std::cout.flush();
            return;
        }

        mandel_infer::InferOptions options = infer_options_;
        options.re_min = x_min + origin_offset_x_;
        options.re_max = x_max + origin_offset_x_;
        options.im_min = y_min + origin_offset_y_;
        options.im_max = y_max + origin_offset_y_;
        options.exact_period = exact_period;
        options.shortest_binary = shortest_binary;

        char buffer[256];
        std::snprintf(buffer, sizeof(buffer),
                      "[infer] view re=[%.12g, %.12g], im=[%.12g, %.12g]\n",
                      options.re_min, options.re_max, options.im_min,
                      options.im_max);
        std::cout << buffer;
        if (shortest_binary) {
            std::cout << "[infer] selecting the angle with the shortest "
                         "binary expansion in the visible Böttcher-angle "
                         "arc...\n";
        } else {
            std::snprintf(buffer, sizeof(buffer),
                          "[infer] searching external angles with exact "
                          "eventual period %llu...\n",
                          static_cast<unsigned long long>(exact_period));
            std::cout << buffer;
        }
        std::cout.flush();

        mandel_infer::InferResult result = mandel_infer::infer(options);
        if (result.ok && !result.landing_inside_view &&
            !result.selected.angles.empty()) {
            // The best inferred landing point lies outside the current view.
            // Widen (and if necessary pan) the view so that it becomes
            // visible together with the region the user was looking at.
            const double landing_x =
                result.selected.landing_re - origin_offset_x_;
            const double landing_y =
                result.selected.landing_im - origin_offset_y_;
            if (include_world_point(landing_x, landing_y)) {
                result.landing_inside_view = true;
                result.message =
                    "inference succeeded; view widened to include the "
                    "landing point";
            }
        }

        if (result.arc.valid) {
            std::snprintf(buffer, sizeof(buffer),
                          "[infer] Böttcher angle arc: start=%.12f, "
                          "width=%.6g (%zu escaped of %zu samples)\n",
                          result.arc.start, result.arc.width,
                          result.arc.escaped, result.arc.samples);
            std::cout << buffer;
        }
        std::snprintf(buffer, sizeof(buffer),
                      "[infer] searched %zu angles, found %zu multi-ray "
                      "group(s)\n",
                      result.candidates, result.groups);
        std::cout << buffer;
        std::cout << "[infer] result: " << result.message << '\n';

        if (!result.ok || result.selected.angles.empty()) {
            inferred_ = {};
            std::cout.flush();
            return;
        }

        inferred_ = result;
        const mandel_infer::AngleGroup& selected = result.selected;
        std::snprintf(buffer, sizeof(buffer),
                      "[infer] selected group: %zu angle(s), span=%.9g "
                      "turns, landing %s current view\n",
                      selected.angles.size(), selected.span,
                      result.landing_inside_view ? "inside" : "outside");
        std::cout << buffer;
        for (const std::string& angle : selected.angles) {
            std::cout << "[infer]   angle " << angle << '\n';
        }
        std::cout << "[infer] landing re = " << selected.landing_re_text
                  << '\n';
        std::cout << "[infer] landing im = " << selected.landing_im_text
                  << '\n';
        std::cout.flush();
    }

    int handle_key(int key) {
        const Rect plot = plot_rect();
        switch (key) {
        case 'f':
        case 'F':
        case FL_Home:
            fit_view();
            update_hover(mouse_x_, mouse_y_);
            redraw();
            return 1;

        case '1':
            run_inference(0, true);
            update_hover(mouse_x_, mouse_y_);
            redraw();
            return 1;

        case '2':
        case '3':
        case '4':
        case '5':
        case '6':
        case '7':
        case '8':
        case '9':
            run_inference(static_cast<std::uint64_t>(key - '0'), false);
            update_hover(mouse_x_, mouse_y_);
            redraw();
            return 1;

        case '0':
        case 'r':
        case 'R': {
            const char* text = fl_input(
                "Enter the exact eventual period to search (1-32):", "10");
            if (text == nullptr) {
                return 1;
            }
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(text, &end, 10);
            if (end == text || *end != '\0' || parsed < 1 || parsed > 32) {
                fl_alert("Period must be an integer between 1 and 32.");
                return 1;
            }
            run_inference(static_cast<std::uint64_t>(parsed), false);
            update_hover(mouse_x_, mouse_y_);
            redraw();
            return 1;
        }

        case 'c':
        case 'C':
            if (set_origin_to_nearest_endpoint()) {
                // The coordinate frame changed, so an image computed in the
                // old frame is no longer valid.  It will be rebuilt from the
                // next view when the M-set layer is visible.
                mandelbrot_.valid = false;
                update_hover(mouse_x_, mouse_y_);
                redraw();
            }
            return 1;

        case 'm':
        case 'M':
            show_mandelbrot_ = !show_mandelbrot_;
            redraw();
            return 1;

        case 'p':
        case 'P':
            cycle_precision((Fl::event_state() & FL_SHIFT) != 0 ? -1 : 1);
            return 1;

        case FL_F + 5:
            recompute_mandelbrot();
            update_hover(mouse_x_, mouse_y_);
            redraw();
            return 1;

        case FL_F + 1:
            show_help_ = !show_help_;
            redraw();
            return 1;

        case 'l':
        case 'L':
            show_legend_ = !show_legend_;
            redraw();
            return 1;

        case 'q':
        case 'Q':
        case FL_Escape:
            if (Fl_Window* parent = window()) {
                parent->hide();
            }
            return 1;

        case '+':
        case '=':
            if (plot.w > 0 && plot.h > 0) {
                zoom_at(plot.x + plot.w / 2, plot.y + plot.h / 2,
                        kZoomFactor);
                update_hover(mouse_x_, mouse_y_);
                redraw();
            }
            return 1;

        case '-':
        case '_':
            if (plot.w > 0 && plot.h > 0) {
                zoom_at(plot.x + plot.w / 2, plot.y + plot.h / 2,
                        1.0 / kZoomFactor);
                update_hover(mouse_x_, mouse_y_);
                redraw();
            }
            return 1;

        case FL_Left:
            pan_by_pixels(-plot.w * 0.1, 0.0);
            update_hover(mouse_x_, mouse_y_);
            redraw();
            return 1;

        case FL_Right:
            pan_by_pixels(plot.w * 0.1, 0.0);
            update_hover(mouse_x_, mouse_y_);
            redraw();
            return 1;

        case FL_Up:
            pan_by_pixels(0.0, plot.h * 0.1);
            update_hover(mouse_x_, mouse_y_);
            redraw();
            return 1;

        case FL_Down:
            pan_by_pixels(0.0, -plot.h * 0.1);
            update_hover(mouse_x_, mouse_y_);
            redraw();
            return 1;

        default:
            return 0;
        }
    }

    void draw_title_bar() const {
        fl_color(title_background());
        fl_rectf(0, 0, w(), kTitleBarHeight);
        fl_color(border_color());
        fl_line(0, kTitleBarHeight, w(), kTitleBarHeight);

        fl_font(FL_HELVETICA_BOLD, 15);
        fl_color(text_color());
        const char* title = "Mandelbrot Ray Viewer";
        int title_width = 0;
        int title_height = 0;
        fl_measure(title, title_width, title_height, 0);
        fl_draw(title, 16, 24);

        fl_font(FL_HELVETICA, 11);
        fl_color(muted_text_color());
        fl_draw("Drag: pan | Wheel: zoom | F: fit | C: origin | 1: shortest binary | 2-9: period | 0/R: period dialog | F5: recompute M-set | M: M-set | F1: help | Q: quit",
                16, 43);

        char info[160];
        if (total_land_points_ > 0) {
            std::snprintf(info, sizeof(info),
                          "%zu trajectories | %zu points | %zu landing",
                          trajectories_.size(), total_points_,
                          total_land_points_);
        } else {
            std::snprintf(info, sizeof(info), "%zu trajectories | %zu points",
                          trajectories_.size(), total_points_);
        }
        int info_width = 0;
        int info_height = 0;
        fl_measure(info, info_width, info_height, 0);
        if (16 + title_width + 20 + info_width <= w() - 16) {
            fl_draw(info, w() - 16 - info_width, 24);
        }
    }

    void draw_grid(const Rect& plot) const {
        WorldRect rect;
        if (!visible_world_rect_big(plot, rect)) {
            return;
        }

        const NiceStep selection = select_nice_step(
            90.0 / mpfr_get_d(view_.scale.get(), MPFR_RNDN));
        BigFloat step(kViewPrecisionBits);
        make_nice_step(selection, step);
        const Ticks x_ticks = make_ticks(rect.x_min, rect.x_max, step);
        const Ticks y_ticks = make_ticks(rect.y_min, rect.y_max, step);

        fl_color(grid_color());
        for (const BigFloat& value : x_ticks.values) {
            const double sx = screen_x(value, plot);
            if (!std::isfinite(sx)) {
                continue;
            }
            const int px = static_cast<int>(std::lround(sx));
            if (px < plot.x || px > plot.x + plot.w - 1) {
                continue;
            }
            fl_line(px, plot.y, px, plot.y + plot.h - 1);
        }
        for (const BigFloat& value : y_ticks.values) {
            const double sy = screen_y(value, plot);
            if (!std::isfinite(sy)) {
                continue;
            }
            const int py = static_cast<int>(std::lround(sy));
            if (py < plot.y || py > plot.y + plot.h - 1) {
                continue;
            }
            fl_line(plot.x, py, plot.x + plot.w - 1, py);
        }

        fl_color(axis_color());
        if (mpfr_cmp_ui(rect.x_min.get(), 0) <= 0 &&
            mpfr_cmp_ui(rect.x_max.get(), 0) >= 0) {
            const double sx = screen_x(0.0, plot);
            if (std::isfinite(sx)) {
                const int px = static_cast<int>(std::lround(sx));
                if (px >= plot.x && px <= plot.x + plot.w - 1) {
                    fl_line(px, plot.y, px, plot.y + plot.h - 1);
                }
            }
        }
        if (mpfr_cmp_ui(rect.y_min.get(), 0) <= 0 &&
            mpfr_cmp_ui(rect.y_max.get(), 0) >= 0) {
            const double sy = screen_y(0.0, plot);
            if (std::isfinite(sy)) {
                const int py = static_cast<int>(std::lround(sy));
                if (py >= plot.y && py <= plot.y + plot.h - 1) {
                    fl_line(plot.x, py, plot.x + plot.w - 1, py);
                }
            }
        }
    }

    bool point_on_screen(const Point& point, const Rect& plot, int& px,
                         int& py) const {
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
            return false;
        }
        const double sx = screen_x(point.x, plot);
        const double sy = screen_y(point.y, plot);
        if (!std::isfinite(sx) || !std::isfinite(sy)) {
            return false;
        }
        px = static_cast<int>(std::lround(sx));
        py = static_cast<int>(std::lround(sy));
        return px >= plot.x && px <= plot.x + plot.w &&
               py >= plot.y && py <= plot.y + plot.h;
    }

    bool visible_point(const Point& point, const Rect& plot, int& px,
                       int& py) const {
        return point_on_screen(point, plot, px, py) && plot.contains(px, py);
    }

    std::size_t count_visible_points(const Rect& plot) const {
        std::size_t count = 0;
        for (const Trajectory& trajectory : trajectories_) {
            for (const Point& point : trajectory.points) {
                int px = 0;
                int py = 0;
                if (visible_point(point, plot, px, py)) {
                    ++count;
                }
            }
            for (const Point& point : trajectory.land_points) {
                int px = 0;
                int py = 0;
                if (visible_point(point, plot, px, py)) {
                    ++count;
                }
            }
        }
        return count;
    }

    void draw_trajectories(const Rect& plot,
                           std::size_t visible_points) const {
        fl_line_style(FL_SOLID, 2);
        for (std::size_t i = 0; i < trajectories_.size(); ++i) {
            const std::vector<Point>& points = trajectories_[i].points;
            if (points.size() < 2) {
                continue;
            }
            fl_color(trajectory_color(i));

            bool previous_valid = false;
            double previous_x = 0.0;
            double previous_y = 0.0;
            for (const Point& point : points) {
                double current_x = 0.0;
                double current_y = 0.0;
                bool current_valid = std::isfinite(point.x) &&
                                     std::isfinite(point.y);
                if (current_valid) {
                    current_x = screen_x(point.x, plot);
                    current_y = screen_y(point.y, plot);
                    current_valid = std::isfinite(current_x) &&
                                    std::isfinite(current_y);
                }

                if (previous_valid && current_valid) {
                    double x0 = previous_x;
                    double y0 = previous_y;
                    double x1 = current_x;
                    double y1 = current_y;
                    if (clip_segment(x0, y0, x1, y1, plot.x, plot.y,
                                     plot.x + plot.w - 1.0,
                                     plot.y + plot.h - 1.0)) {
                        fl_line(static_cast<int>(std::lround(x0)),
                                static_cast<int>(std::lround(y0)),
                                static_cast<int>(std::lround(x1)),
                                static_cast<int>(std::lround(y1)));
                    }
                }
                previous_valid = current_valid;
                previous_x = current_x;
                previous_y = current_y;
            }
        }
        fl_line_style(0);

        if (visible_points < kDetailPointLimit) {
            for (std::size_t i = 0; i < trajectories_.size(); ++i) {
                const std::vector<Point>& points = trajectories_[i].points;
                fl_color(trajectory_color(i));
                for (std::size_t j = 0; j < points.size(); ++j) {
                    if (j == 0 || j + 1 == points.size()) {
                        continue;
                    }
                    int px = 0;
                    int py = 0;
                    if (visible_point(points[j], plot, px, py)) {
                        fl_pie(px - 3, py - 3, 7, 7, 0.0, 360.0);
                    }
                }
            }
        }

        for (std::size_t i = 0; i < trajectories_.size(); ++i) {
            const std::vector<Point>& points = trajectories_[i].points;
            if (points.empty()) {
                continue;
            }
            fl_color(trajectory_color(i));
            int px = 0;
            int py = 0;
            if (points.size() == 1) {
                if (point_on_screen(points.front(), plot, px, py)) {
                    fl_pie(px - 3, py - 3, 7, 7, 0.0, 360.0);
                }
                continue;
            }
            if (point_on_screen(points.front(), plot, px, py)) {
                fl_rectf(px - 2, py - 2, 5, 5);
            }
            if (point_on_screen(points.back(), plot, px, py)) {
                fl_pie(px - 3, py - 3, 7, 7, 0.0, 360.0);
            }
        }

        for (std::size_t i = 0; i < trajectories_.size(); ++i) {
            if (trajectories_[i].land_points.empty()) {
                continue;
            }
            fl_color(trajectory_color(i));
            fl_line_style(FL_SOLID, 2);
            for (const Point& point : trajectories_[i].land_points) {
                int px = 0;
                int py = 0;
                if (!point_on_screen(point, plot, px, py)) {
                    continue;
                }
                fl_line(px - 6, py - 6, px + 6, py + 6);
                fl_line(px - 6, py + 6, px + 6, py - 6);
            }
            fl_line_style(0);
        }
    }

    void draw_inferred(const Rect& plot) const {
        if (!inferred_.ok) {
            return;
        }
        const mandel_infer::AngleGroup& selected = inferred_.selected;

        if (!selected.rays.empty()) {
            fl_line_style(FL_SOLID, 2);
            fl_color(inferred_ray_color());
            for (const std::vector<mandel_infer::RayPoint>& ray :
                 selected.rays) {
                bool previous_valid = false;
                double previous_x = 0.0;
                double previous_y = 0.0;
                for (const mandel_infer::RayPoint& point : ray) {
                    const double world_x = point.re - origin_offset_x_;
                    const double world_y = point.im - origin_offset_y_;
                    bool current_valid = std::isfinite(world_x) &&
                                         std::isfinite(world_y);
                    double current_x = 0.0;
                    double current_y = 0.0;
                    if (current_valid) {
                        current_x = screen_x(world_x, plot);
                        current_y = screen_y(world_y, plot);
                        current_valid = std::isfinite(current_x) &&
                                        std::isfinite(current_y);
                    }
                    if (previous_valid && current_valid) {
                        double x0 = previous_x;
                        double y0 = previous_y;
                        double x1 = current_x;
                        double y1 = current_y;
                        if (clip_segment(x0, y0, x1, y1, plot.x, plot.y,
                                         plot.x + plot.w - 1.0,
                                         plot.y + plot.h - 1.0)) {
                            fl_line(static_cast<int>(std::lround(x0)),
                                    static_cast<int>(std::lround(y0)),
                                    static_cast<int>(std::lround(x1)),
                                    static_cast<int>(std::lround(y1)));
                        }
                    }
                    previous_valid = current_valid;
                    previous_x = current_x;
                    previous_y = current_y;
                }
            }
            fl_line_style(0);
        }

        const double landing_x = selected.landing_re - origin_offset_x_;
        const double landing_y = selected.landing_im - origin_offset_y_;
        if (std::isfinite(landing_x) && std::isfinite(landing_y)) {
            const double sx = screen_x(landing_x, plot);
            const double sy = screen_y(landing_y, plot);
            if (std::isfinite(sx) && std::isfinite(sy)) {
                const int px = static_cast<int>(std::lround(sx));
                const int py = static_cast<int>(std::lround(sy));
                if (px >= plot.x - 12 && px <= plot.x + plot.w + 12 &&
                    py >= plot.y - 12 && py <= plot.y + plot.h + 12) {
                    fl_color(inferred_landing_color());
                    fl_line_style(FL_SOLID, 3);
                    fl_line(px - 9, py - 9, px + 9, py + 9);
                    fl_line(px - 9, py + 9, px + 9, py - 9);
                    fl_line_style(0);
                    fl_pie(px - 4, py - 4, 9, 9, 0.0, 360.0);
                }
            }
        }
    }

    void draw_inferred_info(const Rect& plot) const {
        if (!inferred_.ok || inferred_.selected.angles.empty()) {
            return;
        }

        const int padding = 8;
        const int line_height = 15;
        const int max_text_width = std::max(80, std::min(plot.w - 16, 440));
        const mandel_infer::AngleGroup& selected = inferred_.selected;
        fl_font(FL_HELVETICA, 11);

        std::vector<std::string> lines;
        char header[192];
        std::snprintf(header, sizeof(header),
                      "Inferred %zu angle(s), span %.6g turns%s",
                      selected.angles.size(), selected.span,
                      inferred_.landing_inside_view
                          ? ""
                          : " (landing outside view)");
        lines.push_back(truncate_text(header, max_text_width));
        const std::size_t max_angles = 6;
        for (std::size_t i = 0;
             i < selected.angles.size() && i < max_angles; ++i) {
            lines.push_back(truncate_text("  " + selected.angles[i],
                                          max_text_width));
        }
        if (selected.angles.size() > max_angles) {
            lines.push_back("  ... " +
                            std::to_string(selected.angles.size() -
                                           max_angles) +
                            " more");
        }
        lines.push_back(truncate_text(
            "landing re = " + selected.landing_re_text, max_text_width));
        lines.push_back(truncate_text(
            "        im = " + selected.landing_im_text, max_text_width));

        const int max_rows =
            std::max(1, (plot.h - 16 - 2 * padding) / line_height);
        if (static_cast<int>(lines.size()) > max_rows) {
            lines.resize(static_cast<std::size_t>(max_rows));
            if (!lines.empty()) {
                lines.back() =
                    truncate_text(lines.back() + "...", max_text_width);
            }
        }

        int text_width = 0;
        for (const std::string& line : lines) {
            int tw = 0;
            int th = 0;
            fl_measure(line.c_str(), tw, th, 0);
            text_width = std::max(text_width, tw);
        }
        const int box_width =
            std::min(text_width, max_text_width) + 2 * padding;
        const int box_height =
            2 * padding + static_cast<int>(lines.size()) * line_height;
        int box_x = plot.x + 8;
        int box_y = plot.y + plot.h - box_height - 8;
        if (box_x + box_width > plot.x + plot.w - 4) {
            box_x = plot.x + plot.w - box_width - 4;
        }
        if (box_y < plot.y + 4) {
            box_y = plot.y + 4;
        }
        box_x = std::max(box_x, plot.x);
        box_y = std::max(box_y, plot.y);

        fl_color(info_background());
        fl_rectf(box_x, box_y, box_width, box_height);
        fl_color(border_color());
        fl_rect(box_x, box_y, box_width, box_height);
        fl_color(text_color());
        for (std::size_t i = 0; i < lines.size(); ++i) {
            fl_draw(lines[i].c_str(), box_x + padding,
                    box_y + padding +
                        static_cast<int>(i + 1) * line_height - 3);
        }
    }

    void draw_detail_hint(const Rect& plot,
                          std::size_t visible_points) const {
        if (visible_points >= kDetailPointLimit || trajectories_.empty()) {
            return;
        }

        const char* message = "No more detail available";
        fl_font(FL_HELVETICA, 11);
        int text_width = 0;
        int text_height = 0;
        fl_measure(message, text_width, text_height, 0);

        const int padding = 8;
        const int line_height = std::max(16, text_height);
        const int box_width = text_width + 2 * padding;
        const int box_height = line_height + 2 * padding;
        if (box_width > plot.w - 8 || box_height > plot.h - 8) {
            return;
        }

        int box_x = plot.x + (plot.w - box_width) / 2;
        const int box_y = plot.y + plot.h - box_height - 12;
        box_x = std::clamp(box_x, plot.x + 4,
                           plot.x + plot.w - box_width - 4);

        fl_color(info_background());
        fl_rectf(box_x, box_y, box_width, box_height);
        fl_color(border_color());
        fl_rect(box_x, box_y, box_width, box_height);
        fl_color(text_color());
        fl_draw(message, box_x + padding,
                box_y + padding + line_height - 3);
    }

    std::vector<std::string> wrap_origin_value(const std::string& label,
                                               const std::string& value,
                                               int max_chars) const {
        const int limit = std::max(16, max_chars);
        std::vector<std::string> lines;
        std::string current = label + " = ";
        std::size_t position = 0;
        while (position < value.size()) {
            if (static_cast<int>(current.size()) >= limit) {
                lines.push_back(current);
                current = "    ";
            }
            const int available = limit - static_cast<int>(current.size());
            const std::size_t take =
                std::min(value.size() - position,
                         static_cast<std::size_t>(available));
            current.append(value, position, take);
            position += take;
            if (position < value.size()) {
                lines.push_back(current);
                current = "    ";
            }
        }
        lines.push_back(current);
        return lines;
    }

    int draw_center_info(const Rect& plot) const {
        if (plot.w <= 0 || plot.h <= 0) {
            return 0;
        }

        const int padding = 8;
        const int line_height = 15;
        int panel_limit = std::max(160, plot.w - 240);
        panel_limit = std::min(panel_limit, std::max(80, plot.w - 16));
        const int max_text_width = panel_limit - 2 * padding;

        fl_font(FL_HELVETICA, 11);
        const int display_digits = view_display_digits(60);
        const std::string re_text =
            format_mpfr_general(view_.center_x.get(), display_digits);
        const std::string im_text =
            format_mpfr_general(view_.center_y.get(), display_digits);

        std::vector<std::string> lines;
        lines.push_back(truncate_text(
            origin_set_ ? "Center (relative, ticks are offsets):"
                        : "Center (ticks are offsets):",
            max_text_width));
        lines.push_back(
            truncate_text(std::string("re = ") + re_text, max_text_width));
        lines.push_back(
            truncate_text(std::string("im = ") + im_text, max_text_width));

        int text_width = 0;
        for (const std::string& line : lines) {
            int tw = 0;
            int th = 0;
            fl_measure(line.c_str(), tw, th, 0);
            text_width = std::max(text_width, tw);
        }
        const int box_width =
            std::min(text_width, max_text_width) + 2 * padding;
        const int box_height =
            2 * padding + static_cast<int>(lines.size()) * line_height;
        int box_x = plot.x + 8;
        int box_y = plot.y + 8;
        if (box_x + box_width > plot.x + plot.w - 4) {
            box_x = plot.x + plot.w - box_width - 4;
        }
        if (box_y + box_height > plot.y + plot.h - 4) {
            box_y = plot.y + plot.h - box_height - 4;
        }
        box_x = std::max(box_x, plot.x);
        box_y = std::max(box_y, plot.y);

        fl_color(info_background());
        fl_rectf(box_x, box_y, box_width, box_height);
        fl_color(border_color());
        fl_rect(box_x, box_y, box_width, box_height);
        fl_color(text_color());
        for (std::size_t i = 0; i < lines.size(); ++i) {
            fl_draw(lines[i].c_str(), box_x + padding,
                    box_y + padding +
                        static_cast<int>(i + 1) * line_height - 3);
        }
        return box_height + 4;
    }

    void draw_origin_info(const Rect& plot, int top_offset) const {
        if (!origin_set_) {
            return;
        }

        const int padding = 8;
        const int line_height = 15;
        int panel_limit = std::max(160, plot.w - 240);
        panel_limit = std::min(panel_limit, std::max(80, plot.w - 16));
        const int max_text_width = panel_limit - 2 * padding;

        fl_font(FL_HELVETICA, 11);
        const double digit_width =
            std::max(1.0, static_cast<double>(fl_width("0123456789")) / 10.0);
        const int line_chars = std::max(
            16, static_cast<int>(std::floor(max_text_width / digit_width)));

        std::vector<std::string> lines;
        lines.push_back(
            truncate_text("Origin: endpoint of " + origin_name_, max_text_width));
        const std::vector<std::string> re_lines =
            wrap_origin_value("re", origin_x_text_, line_chars);
        const std::vector<std::string> im_lines =
            wrap_origin_value("im", origin_y_text_, line_chars);
        lines.insert(lines.end(), re_lines.begin(), re_lines.end());
        lines.insert(lines.end(), im_lines.begin(), im_lines.end());

        const int max_rows = std::max(
            1, (plot.h - 16 - top_offset - 2 * padding) / line_height);
        if (static_cast<int>(lines.size()) > max_rows) {
            lines.resize(static_cast<std::size_t>(max_rows));
            if (!lines.empty()) {
                lines.back() = truncate_text(lines.back() + "...",
                                             max_text_width);
            }
        }

        int text_width = 0;
        for (const std::string& line : lines) {
            int tw = 0;
            int th = 0;
            fl_measure(line.c_str(), tw, th, 0);
            text_width = std::max(text_width, tw);
        }
        const int box_width = std::min(text_width, max_text_width) + 2 * padding;
        const int box_height =
            2 * padding + static_cast<int>(lines.size()) * line_height;
        int box_x = plot.x + 8;
        int box_y = plot.y + 8 + top_offset;
        if (box_x + box_width > plot.x + plot.w - 4) {
            box_x = plot.x + plot.w - box_width - 4;
        }
        if (box_y + box_height > plot.y + plot.h - 4) {
            box_y = plot.y + plot.h - box_height - 4;
        }
        box_x = std::max(box_x, plot.x);
        box_y = std::max(box_y, plot.y);

        fl_color(info_background());
        fl_rectf(box_x, box_y, box_width, box_height);
        fl_color(border_color());
        fl_rect(box_x, box_y, box_width, box_height);

        fl_color(text_color());
        for (std::size_t i = 0; i < lines.size(); ++i) {
            fl_draw(lines[i].c_str(), box_x + padding,
                    box_y + padding +
                        static_cast<int>(i + 1) * line_height - 3);
        }
    }

    void draw_legend(const Rect& plot) const {
        if (!show_legend_ || trajectories_.empty()) {
            return;
        }

        const int line_height = 16;
        const int padding = 8;
        const int swatch = 10;
        const int gap = 6;
        const int max_text_width = 180;

        const int max_rows =
            std::max(1, (plot.h - 16 - 2 * padding) / line_height);
        const bool has_landing = total_land_points_ > 0;
        const int landing_rows = (has_landing && max_rows > 1) ? 1 : 0;
        const int trajectory_row_limit = max_rows - landing_rows;
        const int total = static_cast<int>(trajectories_.size());
        int count = total;
        bool truncated = false;
        if (count > trajectory_row_limit) {
            if (trajectory_row_limit > 1) {
                count = trajectory_row_limit - 1;
                truncated = true;
            } else if (trajectory_row_limit == 1) {
                count = 1;
            } else {
                count = 0;
            }
        }
        if (count < 1 && landing_rows == 0) {
            return;
        }

        fl_font(FL_HELVETICA, 11);
        int text_width = 0;
        for (int i = 0; i < count; ++i) {
            int tw = 0;
            int th = 0;
            fl_measure(trajectories_[i].name.c_str(), tw, th, 0);
            text_width = std::max(text_width, tw);
        }

        char more_text[64];
        if (truncated) {
            std::snprintf(more_text, sizeof(more_text), "+%d more",
                          total - count);
            int tw = 0;
            int th = 0;
            fl_measure(more_text, tw, th, 0);
            text_width = std::max(text_width, tw);
        }
        if (landing_rows != 0) {
            int tw = 0;
            int th = 0;
            fl_measure("landing point", tw, th, 0);
            text_width = std::max(text_width, tw);
        }
        text_width = std::min(text_width, max_text_width);

        const int rows = count + (truncated ? 1 : 0) + landing_rows;
        const int box_width = 2 * padding + swatch + gap + text_width;
        const int box_height = 2 * padding + rows * line_height;
        int box_x = plot.x + plot.w - box_width - 8;
        int box_y = plot.y + 8;
        if (box_x < plot.x + 4) {
            box_x = plot.x + 4;
        }
        if (box_y + box_height > plot.y + plot.h - 4) {
            box_y = plot.y + plot.h - box_height - 4;
        }
        box_x = std::max(box_x, plot.x);
        box_y = std::max(box_y, plot.y);

        fl_color(legend_background());
        fl_rectf(box_x, box_y, box_width, box_height);
        fl_color(border_color());
        fl_rect(box_x, box_y, box_width, box_height);

        for (int i = 0; i < count; ++i) {
            const int row_y = box_y + padding + i * line_height;
            fl_color(trajectory_color(static_cast<std::size_t>(i)));
            fl_rectf(box_x + padding, row_y + 3, swatch, swatch);
            fl_color(text_color());
            const std::string label =
                truncate_text(trajectories_[i].name, text_width);
            fl_draw(label.c_str(), box_x + padding + swatch + gap,
                    row_y + line_height - 3);
        }

        if (truncated) {
            fl_color(muted_text_color());
            fl_draw(more_text, box_x + padding,
                    box_y + padding + count * line_height + line_height - 3);
        }
        if (landing_rows != 0) {
            const int row_index = count + (truncated ? 1 : 0);
            const int row_y = box_y + padding + row_index * line_height;
            const int marker_x = box_x + padding + swatch / 2;
            const int marker_y = row_y + 3 + swatch / 2;
            fl_color(text_color());
            fl_line_style(FL_SOLID, 2);
            fl_line(marker_x - 4, marker_y - 4, marker_x + 4,
                    marker_y + 4);
            fl_line(marker_x - 4, marker_y + 4, marker_x + 4,
                    marker_y - 4);
            fl_line_style(0);
            const std::string label =
                truncate_text("landing point", text_width);
            fl_draw(label.c_str(), box_x + padding + swatch + gap,
                    row_y + line_height - 3);
        }
    }

    void draw_help_overlay(const Rect& plot) const {
        if (!show_help_) {
            return;
        }

        struct HelpEntry {
            const char* key;
            const char* action;
        };
        static const HelpEntry entries[] = {
            {"Left drag", "pan"},
            {"Mouse wheel", "zoom around the cursor"},
            {"Left double-click", "fit all trajectories"},
            {"Arrow keys", "pan"},
            {"+ / -", "zoom in / out around the view center"},
            {"F / Home", "fit all trajectories"},
            {"C", "set origin to the nearest trajectory endpoint"},
            {"1", "infer from the shortest-binary angle in view"},
            {"2-9", "infer with that exact eventual period"},
            {"0 / R", "enter an exact eventual period (1-32)"},
            {"M", "show / hide the Mandelbrot set"},
            {"P / Shift+P", "cycle M-set precision (forward / backward)"},
            {"F5", "recompute the Mandelbrot-set image"},
            {"L", "show / hide the legend"},
            {"Q / Esc", "quit"},
            {"F1", "show / hide this help"},
        };
        const int entry_count =
            static_cast<int>(sizeof(entries) / sizeof(entries[0]));
        const int padding = 10;
        const int gap = 16;
        const int title_height = 22;
        const int line_height = 15;
        const int max_panel_width = std::max(200, plot.w - 16);
        const int max_panel_height = std::max(80, plot.h - 12);

        fl_font(FL_HELVETICA, 11);
        int key_width = 0;
        int action_width = 0;
        for (int i = 0; i < entry_count; ++i) {
            int tw = 0;
            int th = 0;
            fl_measure(entries[i].key, tw, th, 0);
            key_width = std::max(key_width, tw);
            tw = 0;
            th = 0;
            fl_measure(entries[i].action, tw, th, 0);
            action_width = std::max(action_width, tw);
        }

        const int inner_width = max_panel_width - 2 * padding;
        key_width = std::min(key_width, inner_width / 2);
        const int natural_width =
            padding * 2 + key_width + gap + action_width;
        const int panel_width =
            std::min(max_panel_width, std::max(natural_width, 460));
        const int action_max_width = std::max(
            0, panel_width - 2 * padding - key_width - gap);
        const int available_rows = std::max(
            1, (max_panel_height - 2 * padding - title_height) / line_height);
        int row_count = std::min(entry_count, available_rows);
        const bool truncated = row_count < entry_count;
        if (truncated && row_count > 0) {
            // Keep the final available row for the "more" summary.
            --row_count;
        }
        const int total_rows = row_count + (truncated ? 1 : 0);
        const int panel_height =
            padding * 2 + title_height + total_rows * line_height;

        int panel_x = plot.x + (plot.w - panel_width) / 2;
        int panel_y = plot.y + (plot.h - panel_height) / 2;
        panel_x =
            std::max(plot.x, std::min(panel_x, plot.x + plot.w - panel_width));
        panel_y = std::max(
            plot.y, std::min(panel_y, plot.y + plot.h - panel_height));

        fl_color(info_background());
        fl_rectf(panel_x, panel_y, panel_width, panel_height);
        fl_color(border_color());
        fl_rect(panel_x, panel_y, panel_width, panel_height);

        fl_font(FL_HELVETICA_BOLD, 13);
        fl_color(text_color());
        fl_draw("Keyboard shortcuts", panel_x + padding,
                panel_y + padding + 12);
        fl_font(FL_HELVETICA, 11);
        fl_color(border_color());
        fl_line(panel_x + padding, panel_y + padding + title_height - 6,
                panel_x + panel_width - padding,
                panel_y + padding + title_height - 6);

        for (int i = 0; i < row_count; ++i) {
            const int row_y =
                panel_y + padding + title_height + i * line_height;
            const std::string key = truncate_text(entries[i].key, key_width);
            const std::string action =
                truncate_text(entries[i].action, action_max_width);
            fl_color(text_color());
            fl_draw(key.c_str(), panel_x + padding, row_y + line_height - 4);
            fl_color(muted_text_color());
            fl_draw(action.c_str(), panel_x + padding + key_width + gap,
                    row_y + line_height - 4);
        }
        if (truncated) {
            char more_text[64];
            std::snprintf(more_text, sizeof(more_text),
                          "... %d more shortcuts", entry_count - row_count);
            fl_color(muted_text_color());
            fl_draw(more_text, panel_x + padding,
                    panel_y + padding + title_height +
                        row_count * line_height + line_height - 4);
        }
    }

    void draw_ticks(const Rect& plot) const {
        WorldRect rect;
        if (!visible_world_rect_big(plot, rect)) {
            return;
        }

        const NiceStep selection = select_nice_step(
            90.0 / mpfr_get_d(view_.scale.get(), MPFR_RNDN));
        BigFloat step(kViewPrecisionBits);
        make_nice_step(selection, step);
        const Ticks x_ticks = make_ticks(rect.x_min, rect.x_max, step);
        const Ticks y_ticks = make_ticks(rect.y_min, rect.y_max, step);
        fl_font(FL_HELVETICA, 11);

        char label[64];
        for (const BigFloat& value : x_ticks.values) {
            const double sx = screen_x(value, plot);
            if (!std::isfinite(sx)) {
                continue;
            }
            const int px = static_cast<int>(std::lround(sx));
            if (px < plot.x || px > plot.x + plot.w - 1) {
                continue;
            }

            fl_color(border_color());
            fl_line(px, plot.y + plot.h, px, plot.y + plot.h + 4);

            format_tick_label(value, view_.center_x, x_ticks.step, label,
                              sizeof(label));
            int tw = 0;
            int th = 0;
            fl_measure(label, tw, th, 0);
            if (px - tw / 2 < 0 || px + tw / 2 > w()) {
                continue;
            }
            fl_color(muted_text_color());
            fl_draw(label, px - tw / 2, plot.y + plot.h + 18);
        }

        for (const BigFloat& value : y_ticks.values) {
            const double sy = screen_y(value, plot);
            if (!std::isfinite(sy)) {
                continue;
            }
            const int py = static_cast<int>(std::lround(sy));
            if (py < plot.y || py > plot.y + plot.h - 1) {
                continue;
            }

            fl_color(border_color());
            fl_line(plot.x - 4, py, plot.x, py);

            format_tick_label(value, view_.center_y, y_ticks.step, label,
                              sizeof(label));
            int tw = 0;
            int th = 0;
            fl_measure(label, tw, th, 0);
            const int text_x = plot.x - 8 - tw;
            if (text_x < 2) {
                continue;
            }
            fl_color(muted_text_color());
            fl_draw(label, text_x, py + 4);
        }
    }

    void draw_status(const Rect& plot) const {
        fl_font(FL_HELVETICA, 11);
        fl_color(muted_text_color());

        const char* cursor_label = origin_set_ ? "Cursor (relative)" : "Cursor";
        std::string status;
        if (hover_valid_) {
            const int display_digits = view_display_digits(32);
            status = std::string(cursor_label) + ": re = " +
                     format_mpfr_general(hover_x_.get(), display_digits) +
                     ", im = " +
                     format_mpfr_general(hover_y_.get(), display_digits);
        } else {
            status = std::string(cursor_label) +
                     ": move over the plot to read coordinates";
        }
        fl_draw(status.c_str(), plot.x, h() - 9);

        std::string mandelbrot_status;
        if (!show_mandelbrot_) {
            mandelbrot_status = "M-set: hidden (M)";
        } else if (mandelbrot_.valid) {
            const bool arbitrary =
                mandelbrot::precision_is_arbitrary(mandelbrot_.precision);
            std::string backend =
                mandelbrot_.used_cuda
                    ? (arbitrary ? "CUDA fixed " : "CUDA ")
                    : (arbitrary ? "CPU MPFR " : "CPU ");
            backend += mandelbrot::precision_name(mandelbrot_.precision);
            char buffer[192];
            std::snprintf(buffer, sizeof(buffer),
                          "M-set: %s | %d iterations | %.1f ms",
                          backend.c_str(), mandelbrot_.max_iterations,
                          mandelbrot_.render_ms);
            mandelbrot_status = buffer;
        } else {
            std::string not_computed =
                std::string("M-set: not computed (F5), precision ") +
                mandelbrot::precision_name(precision_);
            mandelbrot_status = not_computed;
        }

        int left_width = 0;
        int left_height = 0;
        fl_measure(status.c_str(), left_width, left_height, 0);
        int right_width = 0;
        int right_height = 0;
        fl_measure(mandelbrot_status.c_str(), right_width, right_height, 0);
        if (plot.x + left_width + 16 + right_width <= plot.x + plot.w) {
            fl_draw(mandelbrot_status.c_str(),
                    plot.x + plot.w - right_width, h() - 9);
        }
    }

    std::vector<Trajectory> trajectories_;
    std::size_t total_points_ = 0;
    std::size_t total_land_points_ = 0;
    View view_;
    bool show_legend_ = true;
    bool show_help_ = false;
    bool dragging_ = false;
    bool hover_valid_ = false;
    int last_x_ = 0;
    int last_y_ = 0;
    int mouse_x_ = -1;
    int mouse_y_ = -1;
    BigFloat hover_x_{kViewPrecisionBits};
    BigFloat hover_y_{kViewPrecisionBits};
    bool origin_set_ = false;
    std::string origin_name_;
    std::string origin_x_text_;
    std::string origin_y_text_;
    double origin_offset_x_ = 0.0;
    double origin_offset_y_ = 0.0;
    mpfr_prec_t shift_precision_bits_ = 64;
    bool show_mandelbrot_ = true;
    mandelbrot::Precision precision_ = mandelbrot::Precision::Double;
    MandelbrotLayer mandelbrot_;
    std::vector<unsigned char> scaled_gray_;
    mandel_infer::InferOptions infer_options_;
    mandel_infer::InferResult inferred_;
};

void print_usage(std::ostream& output) {
    output
        << "Usage: mandel-ray-view [--] <csv-file-or-directory> [...]\n"
        << "\n"
        << "View Mandelbrot external-ray trajectories from CSV files.\n"
        << "Directories are scanned for *.csv files (not recursive).\n"
        << "Each trajectory automatically loads its sibling\n"
        << "<name>_landpoin.csv (or <name>_landpoint.csv) landing point when\n"
        << "present; landing points are drawn as x markers.\n"
        << "\n"
        << "Controls:\n"
        << "  Left-drag             pan\n"
        << "  Mouse wheel           zoom around the cursor\n"
        << "  Arrow keys            pan\n"
        << "  C                     set origin to the nearest trajectory endpoint\n"
        << "  F5                    recompute the Mandelbrot-set image\n"
        << "  M                     show/hide the Mandelbrot-set image\n"
        << "  P                     cycle M-set precision: float, double,\n"
        << "                        256, 512, 1024\n"
        << "  Shift+P               cycle M-set precision backwards\n"
        << "  F, Home, double-click fit all trajectories\n"
        << "  1                     infer from the shortest-binary angle in view\n"
        << "  2-9                   infer with that exact eventual period\n"
        << "  0 or R                ask for an exact eventual period (1-32)\n"
        << "  L                     toggle the legend\n"
        << "  + / -                 zoom in / out\n"
        << "  F1                    show/hide all shortcut help\n"
        << "  Q, Escape             quit\n"
        << "\n"
        << "Reverse-inference options:\n"
        << "  --infer-period N       period limit for key 1 (default 32)\n"
        << "  --infer-factor X       denominator limit = X / arc width\n"
        << "                         (default 64)\n"
        << "  --infer-samples N      Böttcher-angle scan samples per edge\n"
        << "                         (default 4096)\n"
        << "  --precision MODE       initial M-set precision: float, double,\n"
        << "                        256, 512 or 1024 (default double)\n"
        << "\n"
        << "Initial view covers -3 to 3 in both axes (equal aspect).\n"
        << "The Mandelbrot set is drawn behind the trajectories with a\n"
        << "grayscale escape-depth palette; wheel zoom only scales the image.\n"
        << "Arbitrary precision uses MPFR on the CPU and fixed point on CUDA.\n"
        << "CSV files must have re/im columns (x/y is also accepted).\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::filesystem::path> inputs;
        mandel_infer::InferOptions infer_options;
        mandelbrot::Precision initial_precision = mandelbrot::Precision::Double;
        bool options_enabled = true;
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (options_enabled && argument == "--") {
                options_enabled = false;
                continue;
            }
            if (options_enabled && (argument == "-h" || argument == "--help")) {
                print_usage(std::cout);
                return 0;
            }
            if (options_enabled &&
                (argument == "--infer-period" || argument == "--infer-factor" ||
                 argument == "--infer-samples" || argument == "--precision")) {
                if (i + 1 >= argc) {
                    std::cerr << "mandel-ray-view: option '" << argument
                              << "' requires a value\n";
                    return 1;
                }
                const std::string value = argv[++i];
                if (argument == "--precision") {
                    const std::string mode = lower_ascii(value);
                    if (mode == "float") {
                        initial_precision = mandelbrot::Precision::Float;
                    } else if (mode == "double") {
                        initial_precision = mandelbrot::Precision::Double;
                    } else if (mode == "256") {
                        initial_precision = mandelbrot::Precision::Bits256;
                    } else if (mode == "512") {
                        initial_precision = mandelbrot::Precision::Bits512;
                    } else if (mode == "1024") {
                        initial_precision = mandelbrot::Precision::Bits1024;
                    } else {
                        std::cerr << "mandel-ray-view: invalid value '" << value
                                  << "' for " << argument
                                  << " (expected float, double, 256, 512 or "
                                     "1024)\n";
                        return 1;
                    }
                    continue;
                }
                char* end = nullptr;
                if (argument == "--infer-factor") {
                    const double parsed = std::strtod(value.c_str(), &end);
                    if (end == value.c_str() || *end != '\0' ||
                        !std::isfinite(parsed) || !(parsed > 0.0)) {
                        std::cerr << "mandel-ray-view: invalid value '" << value
                                  << "' for " << argument << '\n';
                        return 1;
                    }
                    infer_options.denominator_factor = parsed;
                } else {
                    const unsigned long parsed =
                        std::strtoul(value.c_str(), &end, 10);
                    if (end == value.c_str() || *end != '\0') {
                        std::cerr << "mandel-ray-view: invalid value '" << value
                                  << "' for " << argument << '\n';
                        return 1;
                    }
                    if (argument == "--infer-period") {
                        if (parsed < 1 || parsed > 32) {
                            std::cerr << "mandel-ray-view: --infer-period "
                                         "must be between 1 and 32\n";
                            return 1;
                        }
                        infer_options.max_period = parsed;
                    } else {
                        if (parsed < 1 || parsed > 65536) {
                            std::cerr << "mandel-ray-view: --infer-samples "
                                         "must be between 1 and 65536\n";
                            return 1;
                        }
                        infer_options.scan_samples =
                            static_cast<int>(parsed);
                    }
                }
                continue;
            }
            if (options_enabled && argument.size() > 1 && argument[0] == '-') {
                std::cerr << "mandel-ray-view: unknown option '" << argument
                          << "'\n";
                print_usage(std::cerr);
                return 1;
            }
            inputs.emplace_back(argument);
        }

        if (inputs.empty()) {
            print_usage(std::cerr);
            return 1;
        }

        LoadReport report = load_inputs(inputs);
        for (const std::string& warning : report.warnings) {
            std::cerr << "mandel-ray-view: warning: " << warning << '\n';
        }
        if (report.trajectories.empty()) {
            std::cerr << "mandel-ray-view: no valid CSV trajectories loaded\n";
            return 1;
        }

        std::size_t total_points = 0;
        std::size_t total_land_points = 0;
        for (const Trajectory& trajectory : report.trajectories) {
            total_points += trajectory.points.size();
            total_land_points += trajectory.land_points.size();
        }
        std::cerr << "mandel-ray-view: loaded " << report.trajectories.size()
                  << " trajectories, " << total_points << " points, "
                  << total_land_points << " landing points\n";

        Fl_Double_Window window(1100, 760, "Mandelbrot Ray Viewer");
        TrajectoryViewer viewer(0, 0, window.w(), window.h(),
                                std::move(report.trajectories));
        viewer.set_initial_precision(initial_precision);
        viewer.set_infer_options(infer_options);
        window.resizable(viewer);
        window.size_range(560, 420);
        window.show();
        viewer.take_focus();
        return Fl::run();
    } catch (const std::exception& error) {
        std::cerr << "mandel-ray-view: " << error.what() << '\n';
        return 1;
    }
}
