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
