from zenml import pipeline
from Steps.load_and_split import load_and_split
from Steps.preprocessing import preprocess
from Steps.imbalance_treat import balance_data
from Steps.training import model_training
from Steps.evaluation import evaluate_model
from Steps.docker_settings import docker_settings

@pipeline(settings={'docker':docker_settings},
        enable_cache=False)
def training_pipeline():
    xtrain,ytrain,xtest,ytest = load_and_split()
    xtrain,xtest = preprocess(xtrain,xtest)
    xtrain_b,ytrain_b = balance_data(xtrain,ytrain)
    model = model_training(xtrain_b,ytrain_b)
    evaluate_model(model,xtest,ytest)