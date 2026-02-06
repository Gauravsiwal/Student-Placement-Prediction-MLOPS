from sklearn.metrics import classification_report
from zenml import step

@step
def evaluate_model(model,xtest,ytest):
    ypred = model.predict(xtest)
    print(classification_report(ytest,ypred))

