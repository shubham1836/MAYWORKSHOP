import pandas as pd
import numpy as np
from sklearn.datasets import make_regression
import joblib

print ("imported libs: ")


X,Y = make_regression(n_samples=100,n_features=2,n_targets=1)

print(X)
# print(Y)

from sklearn.linear_model import LinearRegression
LR= LinearRegression()
LR.fit(X,Y)

print("model fitted")

joblib.dump(LR,"src/Linear_Regression.pkl")

print("saved model") 