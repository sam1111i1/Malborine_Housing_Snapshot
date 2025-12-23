import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

#Load The Data
data = pd.read_csv("melb_data.csv")
# print(data)

# Split the data by StratifiedShuffleSplit
data["rooms_cat"] = pd.cut(data["Rooms"],
                           bins=[0.0,1.5,3.0,4.5,6.0,np.inf],
                           labels=[1,2,3,4,5])
# print(data)

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2 , random_state=42)
for train_set , test_set in split.split(data , data["rooms_cat"]):
    strat_train_set = data.loc[train_set].drop("rooms_cat",axis=1)
    strat_test_set = data.loc[test_set].drop("rooms_cat",axis=1)

print(strat_test_set)

#Now we use the training data 
data= strat_train_set.copy()
# print(data.info())

data_features = data.drop("Price", axis=1)
data_labels = data["Price"].copy()

num_attrb_values = ["Suburb","Address","Type","Method","SellerG","Date","CouncilArea","Regionname"]

num_attrb = data_features.drop(num_attrb_values,axis=1).columns.tolist()
cat_attrb = num_attrb_values

print(cat_attrb)

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attrb),
    ("cat", cat_pipeline,cat_attrb)
])

data_prepared = full_pipeline.fit_transform(data_features)

print(data_prepared.shape)

lin_reg = LinearRegression()
lin_reg.fit(data_prepared,data_labels)
# lin_pred = lin_reg.predict(data_prepared)
# lin_rmse = root_mean_squared_error(data_labels,lin_pred)
lin_rmse = -cross_val_score(lin_reg , data_prepared , data_labels ,scoring="neg_root_mean_squared_error", cv=10)
print(pd.Series(lin_rmse).describe())


dec_tree_reg = DecisionTreeRegressor()
dec_tree_reg.fit(data_prepared,data_labels)
# dec_tree_pred = dec_tree_reg.predict(data_prepared)
# dec_tree_rmse = root_mean_squared_error(data_labels,lin_pred)
dec_tree_rmse =-cross_val_score(dec_tree_reg, data_prepared , data_labels ,scoring="neg_root_mean_squared_error", cv=10)
print(pd.Series(dec_tree_rmse).describe())


rand_forest_reg = RandomForestRegressor()
rand_forest_reg.fit(data_prepared,data_labels)
# rand_forest_pred = rand_forest_reg.predict(data_prepared)
# rand_forest_rmse = root_mean_squared_error(data_labels,lin_pred)
rand_forest_rmse =-cross_val_score(rand_forest_reg, data_prepared , data_labels ,scoring="neg_root_mean_squared_error", cv=10)
print(pd.Series(rand_forest_rmse).describe())