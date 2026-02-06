from zenml import step
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler
from typing import Tuple
import joblib


@step
def preprocess(xtrain,xtest)-> Tuple[np.ndarray, np.ndarray]:
    """This function scales the numerical columns"""
    cols = ['cgpa','twelfth_percentage','tenth_percentage']
    
    scaler = RobustScaler()
    preprocessor = ColumnTransformer([("num",scaler,cols)],remainder='passthrough')
    
    xtrain = preprocessor.fit_transform(xtrain)
    xtest = preprocessor.transform(xtest)

    with open(r'Steps\Instances\scaler.joblib','wb') as file:
        joblib.dump(preprocessor,file)

    return xtrain,xtest