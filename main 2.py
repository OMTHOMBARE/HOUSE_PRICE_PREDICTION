import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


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
    ("imputer",SimpleImputer(strategy="median"))
    ("scalar",StandardScaler())
])
#creating pipeline for categorial columns 
cat_pipeline=Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])