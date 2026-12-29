// [[Rcpp::plugins(cpp11)]]
#include <Rcpp.h>
#include <cstdint>
#include <cmath>

// GRTS (Generalized Random Tessellation Stratified) addresses.
//
// The quadtree is never built. For each point we walk down the levels and, at
// every node, the order of the four children is a deterministic function of
// (seed, level, address of the parent node). Any worker that knows the global
// frame (bbox, depth, seed) therefore derives the same address for the same
// location.
namespace grts {

// the 24 permutations of {0, 1, 2, 3}; PERMS[p][q] is the rank of quadrant q
static const int PERMS[24][4] = {
    {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1},
    {0, 3, 1, 2}, {0, 3, 2, 1}, {1, 0, 2, 3}, {1, 0, 3, 2},
    {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0},
    {2, 3, 0, 1}, {2, 3, 1, 0}, {3, 0, 1, 2}, {3, 0, 2, 1},
    {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0}
};

// splitmix64 finaliser: a bijective 64-bit mixing function
inline uint64_t mix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// permutation index (0..23) of the node identified by (level, prefix)
inline int perm_index(uint64_t seed, int level, uint64_t prefix) {
    uint64_t h = mix64(seed);
    h = mix64(h ^ static_cast<uint64_t>(level));
    h = mix64(h ^ prefix);
    return static_cast<int>(h % 24ULL);
}

} // namespace grts

// Rank of the four quadrants of a node, i.e., its randomised child order.
// Quadrants are numbered q = 2 * (row bit) + (column bit).
// [[Rcpp::export]]
Rcpp::IntegerVector C_grts_child_order(double seed, int level, double prefix) {
    int p = grts::perm_index(
        static_cast<uint64_t>(seed), level, static_cast<uint64_t>(prefix)
    );
    return Rcpp::IntegerVector::create(
        grts::PERMS[p][0], grts::PERMS[p][1],
        grts::PERMS[p][2], grts::PERMS[p][3]
    );
}

// GRTS address of each point.
//
// The frame is a square with lower-left corner (xmin, ymin) and side `side`,
// split `depth` times. Points outside are clamped to the border cell.
// The address is the base-4 number formed by the child ranks from the root
// to the deepest level, stored in a double (exact up to depth 26).
// [[Rcpp::export]]
Rcpp::NumericVector C_grts_address(const Rcpp::NumericVector& x,
                                   const Rcpp::NumericVector& y,
                                   double xmin, double ymin, double side,
                                   int depth, double seed) {
    if (x.size() != y.size())
        Rcpp::stop("x and y must have the same length");
    if (depth < 1 || depth > 26)
        Rcpp::stop("depth must be between 1 and 26");
    if (!(side > 0.0))
        Rcpp::stop("side must be positive");
    const uint64_t useed = static_cast<uint64_t>(seed);
    const double ncells = std::ldexp(1.0, depth);  // 2^depth
    const int64_t last = static_cast<int64_t>(ncells) - 1;
    const R_xlen_t n = x.size();
    Rcpp::NumericVector out(n);
    for (R_xlen_t i = 0; i < n; ++i) {
        if (Rcpp::NumericVector::is_na(x[i]) ||
            Rcpp::NumericVector::is_na(y[i])) {
            out[i] = NA_REAL;
            continue;
        }
        int64_t ix = static_cast<int64_t>(
            std::floor((x[i] - xmin) / side * ncells));
        int64_t iy = static_cast<int64_t>(
            std::floor((y[i] - ymin) / side * ncells));
        if (ix < 0) ix = 0; else if (ix > last) ix = last;
        if (iy < 0) iy = 0; else if (iy > last) iy = last;
        uint64_t prefix = 0;
        for (int level = 1; level <= depth; ++level) {
            const int bit = depth - level;
            const int q = static_cast<int>((((iy >> bit) & 1) << 1) |
                                           ((ix >> bit) & 1));
            const int p = grts::perm_index(useed, level, prefix);
            prefix = (prefix << 2) | static_cast<uint64_t>(grts::PERMS[p][q]);
        }
        out[i] = static_cast<double>(prefix);
    }
    return out;
}
