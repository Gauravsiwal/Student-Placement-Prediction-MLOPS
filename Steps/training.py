from zenml import step
import joblib

@step
def model_training(xtrain,ytrain):
    with open(r'D:\MLOPS\Proj3 MLPipeline+MLflow+Deploy\Steps\Instances\final_model.joblib','rb') as file:
        model = joblib.load(file)

    model.fit(xtrain,ytrain)

    with open(r'D:\MLOPS\Proj3 MLPipeline+MLflow+Deploy\Steps\Instances\final_model.joblib','wb') as file:
        joblib.dump(model,file)

    return model 


    
