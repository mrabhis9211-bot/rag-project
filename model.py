import os 
import joblib
import pandas as pd 
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor



MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_atribt , cat_atribt):
    num_pipeline = Pipeline([
        ("imputer" , SimpleImputer(strategy="median")),
        ("scalered" , StandardScaler()),
    ])
    
    cat_pipeline = Pipeline([
    ("onehot" , OneHotEncoder(handle_unknown="ignore")),
    ])

    full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_atribt.columns.tolist()),
    ("cat", cat_pipeline, ["ocean_proximity"]),
    ])
    return full_pipeline

if not os.path.exists(MODEL_FILE):
    house = pd.read_csv("/Users/apple/Downloads/housing.csv")
    house["income_cat"] = pd.cut(house["median_income"], bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf], labels=[1,2,3,4,5])

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for test_index, train_index in split.split(house, house["income_cat"]):
       house.loc[test_index].drop("income_cat" , axis=1).to_csv("input1.csv" , index=False)
    strat_train_set = house.loc[train_index].drop("income_cat", axis=1)
        
    house_label = strat_train_set["median_house_value"]
    house = strat_train_set.drop("median_house_value", axis=1)

    num_atribt = house.drop("ocean_proximity", axis=1)
    cat_atribt = ["ocean_proximity"]

    pipeline = build_pipeline(num_atribt, cat_atribt)
    house_prepared = pipeline.fit_transform(house)
    model = RandomForestRegressor(random_state=42)
    model.fit(house_prepared, house_label)
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    
    input1_data = pd.read_csv("input1.csv")
    transformed_data = pipeline.transform(input1_data)
    predictions = model.predict(transformed_data)
    input1_data["median_house_value"] = predictions
    input1_data.to_csv("output1.csv", index=False)
    print("Inference complete. Results saved to output.csv")

    

    
    
