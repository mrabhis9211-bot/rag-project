import pandas as pd 
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import root_mean_squared_error


house=pd.read_csv("/Users/apple/Downloads/housing.csv")
house["income_cat"] = pd.cut(house["median_income"] , bins=[0.0 , 1.5 , 3.0 , 4.5 , 6.0 , np.inf] , labels=[1,2,3,4,5])

split=StratifiedShuffleSplit(n_splits=1 , test_size=0.2 , random_state=42)
for test_index , train_index in split.split(house , house["income_cat"]):
    strat_train_set=house.loc[train_index].drop("income_cat" , axis=1)
    strat_test_set=house.loc[test_index].drop("income_cat" , axis=1) 
    
house=strat_train_set.copy()

house_label=strat_train_set["median_house_value"]
house=house.drop("median_house_value" , axis=1)

num_atribt=house.drop("ocean_proximity" , axis=1)
cat_atribt=["ocean_proximity"]

num_pipeline=Pipeline([
    ("imputer" , SimpleImputer()),
    ("scaled" , StandardScaler()),
])

cat_pipeline=Pipeline([
    ("onehot" , OneHotEncoder(handle_unknown="ignore")),
])

full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_atribt.columns.tolist()),
    ("cat", cat_pipeline, ["ocean_proximity"]),
])

house_prepared=full_pipeline.fit_transform(house)

#linearregression

lin_reg=LinearRegression()
lin_reg.fit(house_prepared, house_label)
lin_pre=lin_reg.predict(house_prepared)
lin_rmse=root_mean_squared_error(house_label ,lin_pre)
print(lin_rmse)

# DecisionTreeRegressor

dec_tree=DecisionTreeRegressor()
dec_tree.fit(house_prepared , house_label)
dec_pre=dec_tree.predict(house_prepared)
dec_rmse=root_mean_squared_error(house_label , dec_pre)
print(dec_rmse)

#RandomForestRegressor

ran_reg=RandomForestRegressor()
ran_reg.fit(house_prepared , house_label)
ran_pred=ran_reg.predict(house_prepared)
ran_rmse=root_mean_squared_error(house_label , ran_pred)
print(ran_rmse)