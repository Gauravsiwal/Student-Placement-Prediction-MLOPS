from zenml import step
import numpy as np
import pandas as pd
from typing import Tuple
from imblearn.over_sampling import SMOTE

@step
def balance_data(xtrain,ytrain) ->Tuple[np.ndarray,np.ndarray]:
    "This function balances the data"
    sampler = SMOTE(sampling_strategy=0.6)
    xtrain_b,ytrain_b = sampler.fit_resample(xtrain,ytrain)
    return xtrain_b,np.asarray(ytrain_b)