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

# 2. Train baseline model_1 (intentionally underfit) and inspect its fit

# Sequential stacks layers linearly from input to output
model_1 = tf.keras.Sequential([
    # Keras Input layer
    tf.keras.Input(shape=(1,)),
    # Hidden layer with 16 ReLU neurons to introduce nonlinearity
    tf.keras.layers.Dense(16, activation="relu"),
    # Output layer with 1 linear neuron for scalar sine regression
    tf.keras.layers.Dense(1),
])
#rmsprop = optimizer, mse = mean squared error loss, mae = mean absolute error metric
model_1.compile(optimizer="rmsprop", loss="mse", metrics=["mae"])
# Train for 1,000 epochs with mini-batches of 16; history_1 logs loss/MAE per epoch
history_1 = model_1.fit(
    np.asarray(x_train, dtype=np.float32),
    np.asarray(y_train, dtype=np.float32),
    epochs=200,  # try 200 first, then 1000 once confirmed fast
    batch_size=16,
    validation_data=(
        np.asarray(x_validate, dtype=np.float32),
        np.asarray(y_validate, dtype=np.float32),
    ),
    verbose=2,
)
# Run inference on x_train to see how rigidly model_1 approximates the curve
preds_1 = model_1.predict(x_train, verbose=0)

# Compare test ground truth against model_1's predictions (shows underfitting)
plt.figure()
plt.plot(x_test, y_test, "b.", label="Actual")
plt.plot(x_train, preds_1, "r.", label="model_1 Predicted")
plt.legend()
plt.show()

# 3. Train upgraded model_2 (321 params), plot zoomed curves, and evaluate

# Add a second 16-unit ReLU layer to give the network enough capacity for the wave
model_2 = tf.keras.Sequential([
    tf.keras.Input(shape=(1,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1),
])
model_2.compile(optimizer="rmsprop", loss="mse", metrics=["mae"])
# Print layer shapes and parameter counts (should total 321 trainable params)
model_2.summary()
# Train for 600 epochs; validation_data tracks generalization after each epoch
history_2 = model_2.fit(
    x_train, y_train,
    epochs=600,
    batch_size=16,
    validation_data=(x_validate, y_validate),
    verbose=0,
)

# Skip the first 100 epochs so the steep initial drop doesn't flatten the chart
SKIP = 100
epochs_2 = range(1, len(history_2.history["loss"]) + 1)

# Plot training vs. validation MSE loss after epoch 100
plt.figure()
plt.plot(epochs_2[SKIP:], history_2.history["loss"][SKIP:], "g.", label="Training Loss")
plt.plot(epochs_2[SKIP:], history_2.history["val_loss"][SKIP:], "b.", label="Validation Loss")
plt.legend()
plt.show()

# Plot training vs. validation MAE after epoch 100
plt.figure()
plt.plot(epochs_2[SKIP:], history_2.history["mae"][SKIP:], "g.", label="Training MAE")
plt.plot(epochs_2[SKIP:], history_2.history["val_mae"][SKIP:], "b.", label="Validation MAE")
plt.legend()
plt.show()

# Final unbiased evaluation on held-out test data (do not tune hyperparameters on this)
test_loss, test_mae = model_2.evaluate(x_test, y_test, verbose=0)
# Save Keras predictions on x_test for side-by-side comparison with LiteRT/TFLite
keras_test_preds = model_2.predict(x_test, verbose=0)
print(f"Test Loss: {test_loss:.4f}, Test MAE: {test_mae:.4f}")

