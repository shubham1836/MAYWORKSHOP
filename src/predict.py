import joblib

LR = joblib.load("src/Linear_Regression.pkl") 

print("model loaded") 


print(LR.predict([[-0.56113426 , 0.61186228]]))   