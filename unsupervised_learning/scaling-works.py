import matplotlib.pyplot as plt
import numpy as np
import mglearn
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_blobs
from sklearn.preprocessing import MinMaxScaler

x, _ = make_blobs(n_samples=50, centers=5, random_state=5, cluster_std=2)

x_train, x_test = train_test_split(x, random_state=5, test_size=.1)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

axes[0].scatter(x_train[:, 0], x_train[:, 1], c=mglearn.cm2(0), label="Training set", s=60)
axes[0].scatter(x_test[:, 0], x_test[:, 1], c=mglearn.cm2(1), label="Testing set", s=60)
axes[0].set_title("Original data")

#scaled data
scaler = MinMaxScaler()
scaler.fit(x_train)
x_trian_scaled = scaler.transform(x_train)
x_test_scaled = scaler.transform(x_test)

axes[1].scatter(x_trian_scaled[:, 0], x_trian_scaled[:, 1], c=mglearn.cm2(0), label="Training set", s=60)
axes[1].scatter(x_test_scaled[:, 0], x_test_scaled[:, 1], c=mglearn.cm2(1), label="Testing set", s=60)
axes[1].set_title("Scaled data")

#Badly scaled data
test_scaler = MinMaxScaler()
test_scaler.fit(x_test)
x_test_scaled_badly = test_scaler.transform(x_test)

axes[2].scatter(x_trian_scaled[:, 0], x_trian_scaled[:, 1], c=mglearn.cm2(0), label="Training set", s=60)
axes[2].scatter(x_test_scaled_badly[:, 0], x_test_scaled_badly[:, 1], c=mglearn.cm2(1), label="Testing set", s=60)
axes[2].set_title("Badly scaled data")

plt.show()
