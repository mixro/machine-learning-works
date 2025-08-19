from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.model_selection import LeaveOneOut

iris = load_iris()
logreg = LogisticRegression()

# K FOLD
kfold = KFold(n_splits=3, shuffle=True, random_state=0)

kfold_score = cross_val_score(logreg, iris.data, iris.target, cv=kfold)

print("Cross-validation scores on KFold:\n{}\n".format(kfold_score))
print("Cross-validation scores on KFold: {:.2f}\n".format(kfold_score.mean()))

# LEAVE ONE OUT
loo = LeaveOneOut()

loo_score = cross_val_score(logreg, iris.data, iris.target, cv=loo)

print("Number of iterations on Leave one out:\n{}\n".format(len(loo_score)))
print("Cross-validation scores on Leave one out: {:.2f}".format(loo_score.mean()))
