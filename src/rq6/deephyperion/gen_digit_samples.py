import tensorflow as tf
import numpy as np

mnist = tf.keras.datasets.mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()

for f in range(10):
    y_subset = np.where((y_test == f))[0]
    y_str = ", ".join(map(str, y_subset))
    with open(f"bootstraps_{f}", "w") as out:
        out.write(y_str)