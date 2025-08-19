import matplotlib.pyplot as plt
import numpy as np
import mglearn
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsRegressor

x, y = mglearn.datasets.make_wave(n_samples = 40)

x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=0)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
line = np.linspace(-3, 3, 100).reshape(-1, 1)

for n_neighbors, ax in zip([1, 3, 9], axes):

    reg = KNeighborsRegressor(n_neighbors = n_neighbors)
    reg.fit(x_train, y_train)

    ax.plot(line, reg.predict(line))
    ax.plot(x_train, y_train, '^', c=mglearn.cm2(0), markersize=8)
    ax.plot(x_test, y_test, 'v', c=mglearn.cm2(1), markersize=8)

    ax.set_title("{} neighbors(s) \n train score: {:.2f} test score: {:.2f}".format(n_neighbors, reg.score(x_train, y_train), reg.score(x_test, y_test)))
    ax.set_xlabel("Feature")
    ax.set_ylabel("Target")
    axes[0].legend(['Model predictions', "Training data/target", "Test data/target"], loc = "best")

plt.show()