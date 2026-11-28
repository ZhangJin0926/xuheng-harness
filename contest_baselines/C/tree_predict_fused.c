#include <stddef.h>
#include <stdint.h>

/* Evaluate validated numeric tree arrays. All offsets are checked before use. */
int score_forest(const double *x, size_t rows, size_t width,
                 const intptr_t *roots, size_t trees,
                 const intptr_t *features, const double *thresholds,
                 const intptr_t *left, const intptr_t *right,
                 const double *values, size_t nodes, size_t max_depth,
                 double bias, double *scores) {
    if (!x || !width || !trees || !nodes || rows > SIZE_MAX / width ||
        !roots || !features || !thresholds || !left || !right || !values || !scores)
        return 1;
    for (size_t row = 0; row < rows; ++row) {
        const double *sample = x + row * width;
        double result = bias;
        for (size_t t = 0; t < trees; ++t) {
            intptr_t node = roots[t];
            size_t depth = 0;
            while (1) {
                if (node < 0 || (size_t)node >= nodes)
                    return 2;
                if (left[node] == node && right[node] == node)
                    break;
                intptr_t feature = features[node];
                if (depth++ >= max_depth || feature < 0 || (size_t)feature >= width)
                    return 3;
                node = sample[feature] <= thresholds[node] ? left[node] : right[node];
            }
            result += values[node];
        }
        scores[row] = result;
    }
    return 0;
}


#include <math.h>

/* Fixed single-row construction only. Same binary64 subtraction and old forest loop. */
int transform_one_24(const double *x, size_t width,
                     const intptr_t *sensors, size_t count,
                     const double *offset, size_t offsets, double *out) {
    if (!x || !sensors || !offset || !out) return 1;
    if (width != 24 || count != 23 || offsets != 23) return 4;
    for (size_t j = 0; j < 24; ++j) out[j] = x[j];
    for (size_t j = 0; j < 23; ++j) {
        intptr_t index = sensors[j];
        if (index < 0) index += 24; /* NumPy advanced-index negative convention. */
        if (index < 0 || index >= 24) return 6;
        out[24+j] = x[index] - offset[j];
    }
    for (size_t j = 0; j < 47; ++j) if (!isfinite(out[j])) return 5;
    return 0;
}

int score_one_raw24(const double *x, size_t width,
                    const intptr_t *sensors, size_t count,
                    const double *offset, size_t offsets,
                    const intptr_t *roots, size_t trees,
                    const intptr_t *features, const double *thresholds,
                    const intptr_t *left, const intptr_t *right,
                    const double *values, size_t nodes, size_t max_depth,
                    double bias, double *scores) {
    double row[47];
    int code = transform_one_24(x, width, sensors, count, offset, offsets, row);
    if (code) return code;
    return score_forest(row, 1, 47, roots, trees, features, thresholds,
                        left, right, values, nodes, max_depth, bias, scores);
}
