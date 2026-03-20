import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score



#loading the housing dataset
housing=pd.read_csv(r"housing.csv")
# 2. Create a stratified test set based on income category
housing["income_cat"] = pd.cut(
    housing["median_income"],
    bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
    labels=[1, 2, 3, 4, 5]
)

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(housing, housing["income_cat"]):
    strat_train_set = housing.loc[train_index].drop("income_cat", axis=1)
    strat_test_set = housing.loc[test_index].drop("income_cat", axis=1)

#creating a copy of training data which we will be working on

housing=strat_train_set.copy()

#seperating features and label 
housing_labels=housing["median_house_value"].copy()
housing=housing.drop("median_house_value",axis=1)
print(housing,housing_labels)

#seperating numerical and categorial columns
num_attribs=housing.drop("ocean_proximity",axis=1).columns.tolist()

cat_attribs=["ocean_proximity"]

#creating a pipeline for num_attribs columns
num_pipeline=Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scalar",StandardScaler())
])
#creating pipeline for categorial columns 
cat_pipeline=Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])

#constructing a full pipeline
full_pipeline=ColumnTransformer([
    ("num",num_pipeline,num_attribs),
    ("cat",cat_pipeline,cat_attribs)
])

#transformating the data
housing_prepared=full_pipeline.fit_transform(housing)
print(housing_prepared)
print(housing_prepared.shape)

#fitting linear regression model 
lin_regression=LinearRegression()
lin_regression.fit(housing_prepared,housing_labels)
lin_preds=lin_regression.predict(housing_prepared)
#lin_rsme=root_mean_squared_error(housing_labels,lin_preds)
#print(f"The root mean sqaured error of linear model is:{lin_rsme}")

linear_rmses = -cross_val_score(
    lin_regression,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
print(pd.Series(linear_rmses).describe())

#fitting decisiontreeregressor
dtr=DecisionTreeRegressor(random_state=42)
dtr.fit(housing_prepared,housing_labels)
dtr_preds=dtr.predict(housing_prepared)
#dtr_rsme= root_mean_squared_error(housing_labels,dtr_preds)
# print(f"The root mean sqaured error of decision_tree_model is:{dtr_rsme}")
dtree_rmses = -cross_val_score(
    dtr,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
print(pd.Series(dtree_rmses).describe())

#fitting RandomForestRegressor
rfr=RandomForestRegressor(max_depth=5,random_state=42)
rfr.fit(housing_prepared,housing_labels)
rfr_preds=rfr.predict(housing_prepared)
#rfr_rsme= root_mean_squared_error(housing_labels,rfr_preds)
#print(f"The root mean sqaured error of Random_forest_model  is:{rfr_rsme}")
rfr_rmses = -cross_val_score(
    rfr,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
print(pd.Series(rfr_rmses).describe())