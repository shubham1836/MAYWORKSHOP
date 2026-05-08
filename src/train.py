import pandas as pd
import numpy as np
from sklearn.datasets import make_regression
print ("imported libs: ")


X,Y = make_regression(n_samples=100,n_features=2,n_targets=1)

print(X)
print(Y)

print(make_regression) 
