import nbformat as nbf

# Create a new notebook
nb = nbf.v4.new_notebook()

# Exercise 7.i: Averaging Method
cells_7i = [
    nbf.v4.new_markdown_cell("# EXPT NO: 7.i. Implement ensembling techniques (i) Averaging method"),
    nbf.v4.new_code_cell("""# Load the iris dataset
from sklearn import datasets
iris = datasets.load_iris()
# split into train and test datasets
from sklearn.model_selection import train_test_split
# just use the sepal data
X_train, X_test, y_train, y_test = train_test_split(iris.data[:,0:2],iris.target)
# Model the data set using Bagging Classifier
from sklearn.ensemble import BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
classifier = BaggingClassifier(estimator = KNeighborsClassifier(),
                               max_samples = 10,
                               n_estimators = 100)
classifier.fit(X_train,y_train)
# Calculate the score
classifier.score(X_test,y_test)"""),
    nbf.v4.new_code_cell("""classifier_knn = KNeighborsClassifier()
classifier_knn.fit(X_train,y_train)
classifier_knn.score(X_test,y_test)"""),
    nbf.v4.new_code_cell("""import numpy as np
def make_meshgrid(x, y, h=.02):
    x_min, x_max = x.min() - 1, x.max() + 1
    y_min, y_max = y.min() - 1, y.max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    return xx, yy
def plot_contours(ax, clf, xx, yy, **params):
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    out = ax.contourf(xx, yy, Z, **params)
    return out
X0, X1 = iris.data[:,0], iris.data[:, 1]
# Pass the data. make_meshgrid will automatically identify the min and max points to draw the grid
xx, yy = make_meshgrid(X0, X1)
import matplotlib as mpl
import matplotlib.pyplot as plt
%matplotlib inline
mpl.rcParams['figure.dpi'] = 200
# plot the meshgrid
plot_contours(plt, classifier, xx, yy,
              cmap=plt.cm.coolwarm,
              alpha=0.8)
# plot the actual data points for versicolor and virginica
plt.scatter(X0, X1, c=iris.target,
            cmap=plt.cm.coolwarm,
            s=20, edgecolors='k',
            alpha=0.2)""")
]

# Exercise 7.ii: AdaBoost
cells_7ii = [
    nbf.v4.new_markdown_cell("# EXPT NO: 7.ii. Implement Ensembling Techniques (ii) AdaBoost"),
    nbf.v4.new_code_cell("""from sklearn.ensemble import AdaBoostClassifier
classifier_adb = AdaBoostClassifier(n_estimators=100,random_state=100,learning_rate=0.1)
classifier_adb.fit(X_train,y_train)"""),
    nbf.v4.new_code_cell("""AdaBoostClassifier(learning_rate=0.1, n_estimators=100, random_state=100)"""),
    nbf.v4.new_code_cell("""X0, X1 = iris.data[:,0], iris.data[:, 1]
# Pass the data. make_meshgrid will automatically identify the min and max points to draw the grid
xx, yy = make_meshgrid(X0, X1)
import matplotlib as mpl
import matplotlib.pyplot as plt
%matplotlib inline
# plot the meshgrid
plot_contours(plt, classifier_adb, xx, yy,
              cmap=plt.cm.coolwarm,
              alpha=0.8)
# plot the actual data points for versicolor and virginica
plt.scatter(X0, X1, c=iris.target,
            cmap=plt.cm.coolwarm,
            s=20, edgecolors='k',
            alpha=0.2)"""),
    nbf.v4.new_code_cell("""classifier_adb.score(X_test,y_test)""")
]

# Exercise 7.iii: Gradient Descent (with Boston fix)
cells_7iii = [
    nbf.v4.new_markdown_cell("# EXPT NO: 7.iii. Implement Ensembling Techniques (iii) Gradient Descent"),
    nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
from sklearn import datasets

# Fix for deprecated load_boston
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\\\\s+", skiprows=22, header=None)
boston_data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
boston_target = raw_df.values[1::2, 2]
# Original code was using boston.data and boston.target
# We will use boston_data and boston_target instead
"""),
    nbf.v4.new_code_cell("""from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(boston_data[:,[0,4,5]],
boston_target, test_size=0.2, random_state=100)"""),
    nbf.v4.new_code_cell("""from sklearn.ensemble import GradientBoostingRegressor
regressor = GradientBoostingRegressor(n_estimators = 100, max_depth = 4,
learning_rate = 0.05)
regressor.fit(X_train,y_train)"""),
    nbf.v4.new_code_cell("""regressor.feature_importances_"""),
    nbf.v4.new_code_cell("""# r2 score
regressor.score(X_test,y_test)"""),
    nbf.v4.new_code_cell("""from sklearn.linear_model import LinearRegression
regressor_lin = LinearRegression().fit(X_train,y_train)
regressor_lin.score(X_test,y_test)""")
]

nb.cells = cells_7i + cells_7ii + cells_7iii

# Save the notebook
with open('Expt7_EnsembleTechniques.ipynb', 'w') as f:
    nbf.write(nb, f)
