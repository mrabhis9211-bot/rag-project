"""
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

features= [[120,0],[130,0],[150 ,1], [160,1]]
lables=["apple" , "apple" , "orange" , "orange"]
model= DecisionTreeClassifier()
model= model.fit(features , lables)
print(model.predict([[154 ,1]]))


### Visualization decision tree
from sklearn.tree import plot_tree
plt.figure(figsize=(20,10))
plot_tree(model , feature_names=["weight" , "size"] , class_names=["apple" , "orange"] , filled=True)
plt.show()

#__________---------------------------------------------------___________________-----------------

## Generating a synthetic dataset for mobile phones

import numpy as np 
import pandas as pd 

data={
    "camera": np.random.randint(10 , 200 , size=201),
    "battery": np.random.randint(10 , 100 , size=201),
    "price": np.random.randint(100000 , 10000000 , size=201),
    "brand": np.random.choice(["brandA" , "brandB" , "brandC"], size=201), 
    "age": np.random.choice([0 ,1 , 2 , 3 , 4 , 5], size=201),
    "sim": np.random.choice([1 , 2] , size=201),
    "slot_type": np.random.choice(["micro" , "nano" , "normal"] , size=201),
    "cpu_performance": np.random.randint(50 , 100 , size=201)
}
df=pd.DataFrame(data)
print(df.head(20))
print(df.to_csv("mobile_data.csv", index=False))
print(df.to_excel("mobile_data_data12.xlsx" , index=False))

#__________---------------------------------------------------___________________-----------------


### Analyzing the mobile phone dataset
# import numpy as np 
# import pandas as pd 
# import matplotlib.pyplot as plt 
# import seaborn as sns

# data=pd.read_excel("/Users/apple/Documents/MACHINE_LEARING_COURSE/mobile_data_data12.xlsx")
# print(data.head(10))

# _____________________________________________
## |iris dataset using random forest classifier |
# ---------------------------------------------


import pandas as pd 
from sklearn.ensemble import RandomForestClassifier

data=pd.read_excel("data/iris_train_excel.xlsx")
x=data.iloc[: , :  -1]
y=data.iloc[: , -1]


model=RandomForestClassifier()
model=model.fit(x.values , y.values)
predictions=model.predict([[6, 3, 4.8, 1.8], [5.1, 3.5, 1.4, 0.2]])
print(predictions)

data_test=pd.read_excel("data/Iris_test_excel.xlsx")

x_test=data_test.iloc[: , : -1]
predictions=model.predict(x_test.values)
print(predictions)

y_test=data_test.iloc[: , -1]
accuracy = y_test

count = 0
for i in range( 0 , len(predictions)):
    if accuracy[i] == predictions[i]:
        count += 1   
print(f"accuracy is {(count*100)/len(predictions)}%")
"""