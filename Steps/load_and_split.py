import numpy as np
import pandas as pd
from typing import Tuple
from sklearn.model_selection import train_test_split
from zenml import step

@step
def load_and_split() -> Tuple[pd.DataFrame,pd.Series,pd.DataFrame,pd.Series]:
    """This function loads and split the dataset"""
    data_path = r"D:\MLOPS\Proj3 MLPipeline+MLflow+Deploy\Data\final_dataV1\final_data.csv"
    data = pd.read_csv(data_path).dropna()
    y = data['placement_status'].map({"Placed":1,"Not Placed":0})
    x = data.drop(columns='placement_status')
    xtrain,xtest,ytrain,ytest = train_test_split(x,y,train_size=0.75,random_state=4,stratify=y)
    return xtrain,ytrain,xtest,ytest

