import math
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# 1. Generate and split a noisy sine-wave dataset (60% train / 20% val / 20% test)

# Total number of (x, y) datapoints to generate
SAMPLES = 1000

# Fixed seed so the dataset and training run are reproducible across executions
SEED = 1337

# Modern NumPy Generator (instead of np.random.seed)
rng = np.random.default_rng(SEED)

# Seed TensorFlow/Keras random operations for consistent weight initialization
tf.keras.utils.set_random_seed(SEED)

# Draw 1,000 uniformly distributed x values across one full sine period [0, 2*pi]
x_values = rng.uniform(low=0.0, high=2.0 * math.pi, size=SAMPLES).astype(np.float32)
# Shuffle x_values so batches aren't fed in ascending order during training
rng.shuffle(x_values)
# Compute the clean ground-truth sine wave for each x value
y_clean = np.sin(x_values).astype(np.float32)
# Add zero-mean Gaussian noise (std dev = 0.1) to mimic messy real-world sensors
y_values = (y_clean + 0.1 * rng.standard_normal(SAMPLES)).astype(np.float32)

# Plot the clean sine wave ('b.' = blue dots)
plt.figure()
plt.plot(x_values, y_clean, "b.")
plt.title("Clean Sine Wave")
plt.show()

# Plot the noisy sine wave that will be used to train
plt.figure()
plt.plot(x_values, y_values, "b.")
plt.title("Noisy Sine Wave")
plt.show()

# Compute split indices for 60% training, 20% validation, and 20% testing
train_split = int(0.6 * SAMPLES)
test_split = int(0.2 * SAMPLES + train_split)
# Slice x and y into three disjoint partitions using the same indices
x_train, x_validate, x_test = np.split(x_values, [train_split, test_split])
y_train, y_validate, y_test = np.split(y_values, [train_split, test_split])
# Sanity check that no samples were dropped or duplicated
assert (x_train.size + x_validate.size + x_test.size) == SAMPLES

# Visualize the three partitions in different colors to verify coverage
plt.figure()
plt.plot(x_train, y_train, "b.", label="Train")
plt.plot(x_validate, y_validate, "y.", label="Validate")
plt.plot(x_test, y_test, "r.", label="Test")
plt.legend()
plt.show()
