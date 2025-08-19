import matplotlib.pyplot as plt
import numpy as np
import mglearn
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

x, y = mglearn.datasets.make_wave(n_samples = 60)
x_train, x_test, y_train, y_test = train_test_split(x, y, random_state = 40)

lr = LinearRegression().fit(x_train, y_train)
ridge = Ridge(alpha=10).fit(x_train, y_train)


print("Linear testing score {}".format(lr.score(x_test, y_test)))
print("Linear training score {} \n".format(lr.score(x_train, y_train)))

print("Ridge testing score {}".format(ridge.score(x_test, y_test)))
print("Ridge training score {}".format(ridge.score(x_train, y_train)))

plt.show()