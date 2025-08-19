from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris()
logreg = LogisticRegression()

# using cross_val_score instead train_test_split
scores = cross_val_score(logreg, iris.data, iris.target, cv=3)

print("Cross-validation scores: {}\n".format(scores))
print("Average cross-validation score: {:.2f}".format(scores.mean()))
