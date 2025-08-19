import matplotlib.pyplot as plt
import numpy as np
import mglearn
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

cancer = load_breast_cancer()
x_train, x_test, y_train, y_test = train_test_split(cancer.data, cancer.target, stratify=cancer.target, random_state = 42)

tree = DecisionTreeClassifier(max_depth=10).fit(x_train, y_train)

print("Training:, {}".format(tree.score(x_train, y_train)))
print("Test: {} \n".format(tree.score(x_test, y_test)))

print("Feature importance: {}".format(tree.feature_importances_))

#plotting useful features
def plot_feature_importances_cancer(model):
  n_features = cancer.data.shape[1]
  plt.barh(range(n_features), model.feature_importances_, align='center')
  plt.yticks(np.arange(n_features), cancer.feature_names)
  plt.xlabel("Feature importance")
  plt.ylabel("Feature")
plot_feature_importances_cancer(tree)


plt.show()
