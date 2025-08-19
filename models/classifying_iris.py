import numpy as np
from sklearn.model_selection import train_test_split
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier


# load the dataset
from sklearn.datasets import load_iris

iris_dataset = load_iris()


# function to show details of dataset
def dataset_details():
    print("                IRIS IDENTIFICATION MODEL \n")

    print("Keys of iris_dataset: \n{}".format(iris_dataset.keys()))
    print("\n")

    print("First five columns of data: \n{}".format(iris_dataset['data'][:5]))
    print("\n")

    print("Targets: \n{}".format(iris_dataset['target'][:]))
    print("\n")

    print("Targets names: \n{}".format(iris_dataset['target_names']))
    print("\n")

    print("Feature names: \n{}".format(iris_dataset['feature_names']))
    print("\n")

    print("Description: \n{}".format(iris_dataset['DESCR']))
    print("\n")


# splitting the data
X_train, X_test, y_train, y_test = train_test_split(iris_dataset['data'], iris_dataset['target'], test_size=0.25, random_state=0)


def train_test_details():
    print("X_train shape: {}".format(X_train.shape))
    print("X_test shape: {}".format(X_test.shape))
    print("y_train shape: {}".format(y_train.shape))
    print("y_test shape: {}".format(y_test.shape))


# building the model
n_neighbors=3
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train[:,2:], y_train)

# visualizing the data
def visualizing_func():
    x_min, x_max = X_train[:, 2].min() - 1, X_train[:, 2].max() + 1
    y_min, y_max = X_train[:, 3].min() - 1, X_train[:, 3].max() + 1
    h = 0.02
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    cmap_bold = ListedColormap(['darkorange', 'c', 'darkblue'])
    cmap_light = ListedColormap(['orange', 'cyan', 'cornflowerblue'])

    fig = plt.figure()
    ax1 = fig.add_subplot(111)
    ax1.pcolormesh(xx, yy, Z, cmap=cmap_light, shading='gouraud')
    for target in iris_dataset.target_names:
        index = np.where(iris_dataset.target_names == target)[0][0]
        ax1.scatter(X_train[:, 2][y_train == index], X_train[:, 3][y_train == index], cmap=cmap_bold, edgecolor='k', s=20, label=target)
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(y_min, y_max)
    ax1.legend()
    ax1.set_xlabel("petal length (cm)")
    ax1.set_ylabel("petal width (cm)")
    ax1.set_title("3-Class classification (k = %i, weights = '%s')" % (n_neighbors, 'uniform'))
    plt.show()


# making prediction
new_data = np.array([[4, 3.5, 1.2, 0.5]])
prediction = knn.predict(new_data[:,2:])

print("Prediction: {}".format(prediction))
print("Prediction target name: {}".format(iris_dataset['target_names'][prediction]))


# validating the model
y_predict = knn.predict(X_test[:,2:])
print("\nTest set predictions: \n {}".format(y_predict))

print("\nTest set score: {:.2f}".format(knn.score(X_test[:,2:], y_test)))
