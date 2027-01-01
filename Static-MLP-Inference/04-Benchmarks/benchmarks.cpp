#include <chrono>
#include <cmath>
#include <cstdio>
#include "model_weights.h"
#include "test_vectors.h"

// Implemented in inference.cpp using fixed-size arrays and no heap allocation
void mlp_forward(const float input[INPUT_DIM], float output[OUTPUT_DIM]);

int main(void) {
    float max_diff = 0.0f;
    int argmax_matches = 0;

    // Verify each golden sample against Python reference logits and check top-1 class agreement
    for (size_t n = 0; n < NUM_TEST_SAMPLES; ++n) {
        float out[OUTPUT_DIM] = {0.0f};
        mlp_forward(TEST_INPUTS[n], out);

        // Track argmax (highest-scoring output class) for C++ vs. Python
        size_t pred_cls = 0;
        size_t exp_cls = 0;
        for (size_t c = 1; c < OUTPUT_DIM; ++c) {
            if (out[c] > out[pred_cls]) pred_cls = c;
            if (EXPECTED_OUTPUTS[n][c] > EXPECTED_OUTPUTS[n][exp_cls]) exp_cls = c;
        }
        if (pred_cls == exp_cls) {
            ++argmax_matches;
        }

        // Track the largest absolute floating-point difference across all outputs
        for (size_t c = 0; c < OUTPUT_DIM; ++c) {
            float diff = std::fabs(out[c] - EXPECTED_OUTPUTS[n][c]);
            if (diff > max_diff) {
                max_diff = diff;
            }
        }
    }

    // Repeat inference over many iterations so clock jitter averages out across sub-microsecond runs
    const int iterations = 100000;
    float bench_out[OUTPUT_DIM] = {0.0f};
    auto start = std::chrono::steady_clock::now();
    for (int iter = 0; iter < iterations; ++iter) {
        mlp_forward(TEST_INPUTS[iter % NUM_TEST_SAMPLES], bench_out);
    }
    auto end = std::chrono::steady_clock::now();

    double total_us = std::chrono::duration<double, std::micro>(end - start).count();
    double avg_ns = (total_us * 1000.0) / iterations;

    // Compute static memory footprint from compile-time array sizes (no heap allocation)
    size_t weight_bytes = sizeof(W1) + sizeof(b1) + sizeof(W2) + sizeof(b2);
    size_t hidden_bytes = sizeof(float) * HIDDEN_DIM;

    std::printf("=== Static Footprint & Latency Summary ===\n");
    std::printf("Weights & biases RAM: %zu bytes\n", weight_bytes);
    std::printf("Hidden buffer RAM:    %zu bytes\n", hidden_bytes);
    std::printf("Total static RAM:     %zu bytes\n", weight_bytes + hidden_bytes);
    std::printf("Avg inference time:   %.2f ns (%.4f us over %d runs)\n",
                avg_ns, total_us / iterations, iterations);
    std::printf("Max abs diff:         %.2e\n", max_diff);
    std::printf("Top-1 match vs Py:    %d / %d\n", argmax_matches, NUM_TEST_SAMPLES);

    return 0;
}
