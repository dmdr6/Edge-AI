import numpy as np

# 1. Reproducible synthetic 3-class dataset (4 features -> 3 classes)
rng = np.random.default_rng(42)
samples_per_class = 60

c0 = rng.normal(loc=[-1.5,  1.0,  0.5, -0.5], scale=0.6, size=(samples_per_class, 4))
c1 = rng.normal(loc=[ 1.5, -1.0,  0.5,  0.5], scale=0.6, size=(samples_per_class, 4))
c2 = rng.normal(loc=[ 0.0,  1.5, -1.5,  1.0], scale=0.6, size=(samples_per_class, 4))

X = np.vstack([c0, c1, c2]).astype(np.float32)
y = np.array([0] * samples_per_class + [1] * samples_per_class + [2] * samples_per_class)
Y_onehot = np.eye(3, dtype=np.float32)[y]

# Shuffle dataset
perm = rng.permutation(len(X))
X, y, Y_onehot = X[perm], y[perm], Y_onehot[perm]

# 2. Tiny MLP: 4 -> 8 (ReLU) -> 3 (Linear / Softmax Cross-Entropy)
in_dim, hid_dim, out_dim = 4, 8, 3

# W1: (hid_dim, in_dim), b1: (hid_dim,)
W1 = (rng.standard_normal((hid_dim, in_dim)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
b1 = np.zeros(hid_dim, dtype=np.float32)

# W2: (out_dim, hid_dim), b2: (out_dim,)
W2 = (rng.standard_normal((out_dim, hid_dim)) * np.sqrt(2.0 / hid_dim)).astype(np.float32)
b2 = np.zeros(out_dim, dtype=np.float32)


def forward(x_batch: np.ndarray):
    # x_batch: (N, 4)
    z1 = x_batch @ W1.T + b1      # (N, 8)
    a1 = np.maximum(0.0, z1)      # ReLU
    logits = a1 @ W2.T + b2       # (N, 3)
    return z1, a1, logits


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


# 3. Train with batch gradient descent
lr = np.float32(0.05)
epochs = 400
n_samples = len(X)

for epoch in range(epochs):
    z1, a1, logits = forward(X)
    probs = softmax(logits)

    loss = -np.mean(np.sum(Y_onehot * np.log(np.clip(probs, 1e-7, 1.0)), axis=1))

    # Backprop
    d_logits = (probs - Y_onehot) / n_samples           # (N, 3)
    dW2 = d_logits.T @ a1                               # (3, 8)
    db2 = np.sum(d_logits, axis=0)                      # (3,)

    d_a1 = d_logits @ W2                                 # (N, 8)
    d_z1 = d_a1 * (z1 > 0.0).astype(np.float32)          # ReLU derivative
    dW1 = d_z1.T @ X                                     # (8, 4)
    db1 = np.sum(d_z1, axis=0)                           # (8,)

    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

    if (epoch + 1) % 100 == 0:
        acc = np.mean(np.argmax(logits, axis=1) == y) * 100.0
        print(f"Epoch {epoch + 1:3d}/{epochs} | Loss: {loss:.4f} | Train Acc: {acc:.1f}%")


def format_1d_c_array(name: str, arr: np.ndarray) -> str:
    vals = ", ".join(f"{v:.8f}f" for v in arr.flatten())
    return f"static const float {name}[{arr.size}] = {{{vals}}};\n"


def format_2d_c_array(name: str, arr: np.ndarray) -> str:
    rows, cols = arr.shape
    row_strs = []
    for r in range(rows):
        items = ", ".join(f"{arr[r, c]:.8f}f" for c in range(cols))
        row_strs.append(f"    {{{items}}}")
    body = ",\n".join(row_strs)
    return f"static const float {name}[{rows}][{cols}] = {{\n{body}\n}};\n"


# 4. Export model_weights.h
with open("model_weights.h", "w", encoding="utf-8") as f:
    f.write("#ifndef MODEL_WEIGHTS_H\n#define MODEL_WEIGHTS_H\n\n")
    f.write(f"#define INPUT_DIM {in_dim}\n")
    f.write(f"#define HIDDEN_DIM {hid_dim}\n")
    f.write(f"#define OUTPUT_DIM {out_dim}\n\n")
    f.write(format_2d_c_array("W1", W1))
    f.write("\n")
    f.write(format_1d_c_array("b1", b1))
    f.write("\n")
    f.write(format_2d_c_array("W2", W2))
    f.write("\n")
    f.write(format_1d_c_array("b2", b2))
    f.write("\n#endif // MODEL_WEIGHTS_H\n")

# 5. Export 5 golden test vectors to test_vectors.h
num_tests = 5
X_test = X[:num_tests]
_, _, logits_test = forward(X_test)

with open("test_vectors.h", "w", encoding="utf-8") as f:
    f.write("#ifndef TEST_VECTORS_H\n#define TEST_VECTORS_H\n\n")
    f.write("#include \"model_weights.h\"\n\n")
    f.write(f"#define NUM_TEST_SAMPLES {num_tests}\n\n")
    f.write(format_2d_c_array("TEST_INPUTS", X_test))
    f.write("\n")
    f.write(format_2d_c_array("EXPECTED_OUTPUTS", logits_test))
    f.write("\n#endif // TEST_VECTORS_H\n")

print("\nWrote model_weights.h and test_vectors.h successfully.")
