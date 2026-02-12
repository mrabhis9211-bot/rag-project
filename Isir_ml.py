import pandas as pd 
from sklearn.ensemble import RandomForestClassifier

data=pd.read_excel("data/iris_train_excel.xlsx")
 
x=data.iloc[: , : -1]
y=data.iloc[: , -1]
model=RandomForestClassifier()
model=model.fit(x.values , y.values)
predictions1=model.predict([[6, 3, 4.8, 1.8] , [5.1 , 3.5 , 1.4 , 0.2]])
print(predictions1)
print(f"predictions on the training data{predictions1}\n\n\n")

print("--------------------------------------\n\n\n\n")


data_test=pd.read_excel("data/Iris_test_excel.xlsx")
x_test=data_test.iloc[: , : -1]
predictions2 = model.predict(x_test.values)
print(f"predictions on the test data{predictions2}")

y_test=data_test.iloc[: , -1]

accuracy=y_test

count=0
for i in range(0 , len(predictions2)):
    if accuracy[i] == predictions2[i]:
        count += 1

print(f"accuracy is {(count*100)/len(predictions2)}%")
