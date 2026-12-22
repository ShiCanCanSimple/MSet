#ifndef MANDEL_RAY_TRAJECTORY_H
#define MANDEL_RAY_TRAJECTORY_H

// Loading of external-ray trajectory CSV files and their sibling landing
// point CSVs, shared by the trajectory viewer and the animation tool.

#include <mpfr.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace mandel_trajectory {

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

struct Rgb {
    unsigned char r = 0;
    unsigned char g = 0;
    unsigned char b = 0;
};

// Color assigned to the trajectory at `index`, shared by the viewer and the
// animation overlay so the same trajectory keeps the same color in both.
inline Rgb trajectory_palette_color(std::size_t index) {
    static const unsigned char palette[][3] = {
        {102, 194, 255}, {255, 183, 77},  {126, 224, 138}, {255, 120, 120},
        {189, 147, 249}, {255, 220, 100}, {94, 227, 220},  {255, 145, 200},
        {173, 210, 120}, {200, 200, 255}, {255, 160, 100}, {120, 200, 180},
    };
    const std::size_t count = sizeof(palette) / sizeof(palette[0]);
    const unsigned char* color = palette[index % count];
    return Rgb{color[0], color[1], color[2]};
}

inline std::string trim(const std::string& text) {
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const std::size_t last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

inline std::string lower_ascii(std::string text) {
    for (char& ch : text) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    return text;
}

inline bool ends_with(const std::string& text, const std::string& suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) ==
               0;
}

inline bool is_landpoint_name(const std::string& filename) {
    const std::string lower = lower_ascii(filename);
    return ends_with(lower, "_landpoin.csv") ||
           ends_with(lower, "_landpoint.csv");
}

inline std::string landpoint_trajectory_name(const std::string& filename) {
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

inline std::string path_key(const std::filesystem::path& path) {
    std::error_code ec;
    const std::filesystem::path absolute =
        std::filesystem::absolute(path, ec);
    if (ec) {
        return path.lexically_normal().string();
    }
    return absolute.lexically_normal().string();
}

inline std::filesystem::path sibling_landpoint_path(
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

inline std::vector<std::string> split_csv_line(const std::string& line) {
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

inline bool is_digit(char ch) {
    return ch >= '0' && ch <= '9';
}

inline bool parse_real(const std::string& raw, double& value, std::string& text) {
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

inline std::size_t mantissa_digit_count(const std::string& text) {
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

inline mpfr_prec_t precision_for_decimal_digits(std::size_t digits) {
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

inline int find_column(const std::vector<std::string>& header,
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

inline bool load_csv_file(const std::filesystem::path& path, Trajectory& trajectory,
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

inline LoadReport load_inputs(const std::vector<std::filesystem::path>& inputs) {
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

} // namespace mandel_trajectory

#endif // MANDEL_RAY_TRAJECTORY_H
