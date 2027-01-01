#include "model_weights.h"
#include <stddef.h>

static inline float relu(float x) {
    return (x > 0.0f) ? x : 0.0f;
}

void mlp_forward(
    const float input[INPUT_DIM],
    float output[OUTPUT_DIM]
) {
    // Fixed-size activation buffer for hidden layer (no heap allocation)
    float hidden[HIDDEN_DIM];

    // Layer 1: hidden[i] = ReLU(sum_j(W1[i][j] * input[j]) + b1[i])
    for (size_t i = 0; i < HIDDEN_DIM; ++i) {
        float acc = b1[i];
        for (size_t j = 0; j < INPUT_DIM; ++j) {
            acc += W1[i][j] * input[j];
        }
        hidden[i] = relu(acc);
    }

    // Layer 2: output[i] = sum_j(W2[i][j] * hidden[j]) + b2[i]
    for (size_t i = 0; i < OUTPUT_DIM; ++i) {
        float acc = b2[i];
        for (size_t j = 0; j < HIDDEN_DIM; ++j) {
            acc += W2[i][j] * hidden[j];
        }
        output[i] = acc;
    }
}
