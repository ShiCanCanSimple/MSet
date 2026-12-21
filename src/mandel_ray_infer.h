#ifndef MANDEL_RAY_INFER_H
#define MANDEL_RAY_INFER_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mandel_infer {

// A closed arc of external angles measured in turns, [start, start + width].
// Angles are always taken modulo one turn.
struct AngleArc {
    bool valid = false;
    double start = 0.0;
    double width = 0.0;
    std::size_t samples = 0;
    std::size_t escaped = 0;
};

struct RayPoint {
    double re = 0.0;
    double im = 0.0;
};

// One group of external angles that all land at the same boundary point.
struct AngleGroup {
    std::vector<std::string> angles; // exact "p/q" strings, sorted by angle
    double span = 0.0;               // width of the angle arc covered by the group
    double landing_re = 0.0;
    double landing_im = 0.0;
    std::string landing_re_text;
    std::string landing_im_text;
    std::vector<std::vector<RayPoint>> rays; // one trajectory per angle
};

struct InferOptions {
    double re_min = -2.0;
    double re_max = 2.0;
    double im_min = -2.0;
    double im_max = 2.0;

    // Iteration limit for the Böttcher-angle scan of the visible area.
    int scan_iterations = 4096;
    // Number of samples per edge (corners included) used by that scan.
    int scan_samples = 4096;

    // Search space: angles whose denominator is at most denominator_limit and
    // whose eventual period is at most max_period.  The denominator limit is
    // chosen from the width of the visible angle arc so that the search stays
    // stable under deeper zooming.
    std::uint64_t max_period = 32;
    // When nonzero, only angles whose eventual period is exactly this value
    // are searched.  This takes precedence over max_period.
    std::uint64_t exact_period = 0;
    // When true, ignore the period search order and select the rational angle
    // in the visible arc whose canonical binary expansion is shortest
    // (preperiod length plus minimal period length; a finite expansion has no
    // repeating part).  The selected angle's landing group is then used.
    bool shortest_binary = false;
    double denominator_factor = 64.0;
    std::uint64_t min_denominator = 512;
    std::uint64_t max_denominator = 1ULL << 31;
    std::size_t max_candidates = 200000;

    // External rays used to seed the landing-point computation.
    std::uint64_t ray_depth = 72;
    std::uint64_t ray_sharpness = 4;
    std::uint64_t ray_max_iterations = 50;
    std::uint64_t precision_bits = 256;

    // Give up after this many landing-point tests.
    std::size_t max_landing_tests = 64;
};

struct InferResult {
    bool ok = false;
    std::string message;
    AngleArc arc;
    std::size_t candidates = 0;
    std::size_t groups = 0;
    bool landing_inside_view = false;
    AngleGroup selected;
};

// Compute the range of Böttcher angles theta(c) = arg(phi_c(c)) / (2*pi)
// over the escaped points on the border of the given absolute parameter
// rectangle.
AngleArc bottcher_arc(double re_min, double re_max, double im_min,
                      double im_max, int max_iterations, int samples);

// Reverse-infer the external angles associated with the current view:
// scan the visible area for its Böttcher-angle arc, search within that arc
// for groups of angles sharing a landing point, and test groups in descending
// order of angular span.  The first group whose landing point falls inside the
// view is selected and its external rays are traced.  If no tested group lands
// inside the view, the group whose landing point is closest to the view is
// returned with landing_inside_view set to false.
//
// InferOptions::exact_period restricts the search to that exact eventual
// period; InferOptions::shortest_binary selects the angle with the shortest
// canonical binary expansion in the visible arc instead.
InferResult infer(const InferOptions& options);

} // namespace mandel_infer

#endif // MANDEL_RAY_INFER_H
