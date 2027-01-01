#include <cmath>
#include <cstdio>
#include "model_weights.h"
#include "test_vectors.h"

void mlp_forward(const float input[INPUT_DIM], float output[OUTPUT_DIM]);

int main(void) {
    float max_diff = 0.0f;

    for (size_t n = 0; n < NUM_TEST_SAMPLES; ++n) {
        float out[OUTPUT_DIM] = {0.0f};
        mlp_forward(TEST_INPUTS[n], out);

        std::printf("Sample %zu:\n", n);
        for (size_t c = 0; c < OUTPUT_DIM; ++c) {
            float diff = std::fabs(out[c] - EXPECTED_OUTPUTS[n][c]);
            if (diff > max_diff) {
                max_diff = diff;
            }
            std::printf("  class %zu: got=%.6f expected=%.6f (diff=%.2e)\n",
                        c, out[c], EXPECTED_OUTPUTS[n][c], diff);
        }
    }

    std::printf("\nMax abs diff across all test outputs: %.2e\n", max_diff);
    return 0;
}
