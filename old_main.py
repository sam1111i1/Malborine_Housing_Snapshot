import os 
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_attb, cat_attb):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline , num_attb),
        ("cat", cat_pipeline , cat_attb)
    ])

    return full_pipeline

if not os.path.exists(MODEL_FILE):
    data  = pd.read_csv("melb_data.csv")

    data["rooms_cat"] = pd.cut(data["Rooms"],
                           bins=[0.0,1.5,3.0,4.5,6.0,np.inf],
                           labels=[1,2,3,4,5])
    
    split =StratifiedShuffleSplit(n_splits=1 , test_size=0.2 ,random_state=42)
    for train_set , test_set in split.split(data,data["rooms_cat"]):
        data2.loc[test_set].drop("rooms_cat", axis=1).to_csv("input.csv",index=False)
        data2=data.loc[train_set].drop("rooms_cat",axis=1)

    data_labels = data["Price"].copy()
    data_features = data.drop(["Price"],axis=1)
    
    num_attrb_values = ["Suburb","Address","Type","Method","SellerG","Date","CouncilArea","Regionname"]

    num_attrb = data_features.drop(num_attrb_values,axis=1).columns.tolist()
    cat_attrb = num_attrb_values

    pipeline = build_pipeline(num_attrb,cat_attrb)
    data_prepared=pipeline.fit_transform(data_features)

    model = RandomForestRegressor(random_state=42)
    model.fit(data_prepared,data_labels)

    joblib.dump(model , MODEL_FILE)
    joblib.dump(pipeline,PIPELINE_FILE)

    print("Model trained and Saved!")

else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data =pd.read_csv("input.csv")
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data["Price"]=predictions
    input_data.to_csv("output.csv", index=False)
    print("Inference complete .Results saved to output.csv")