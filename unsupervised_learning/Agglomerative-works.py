from sklearn.cluster import AgglomerativeClustering
import matplotlib.pyplot as plt
import numpy as np
import mglearn
from sklearn.datasets import make_blobs

x, y = make_blobs(random_state=3)

agg = AgglomerativeClustering(n_clusters=9)
assignment = agg.fit_predict(x)

mglearn.discrete_scatter(x[:, 0], x[:, 1], assignment)

plt.xlabel("feature 0")
plt.ylabel("Feature 1")

plt.show()
