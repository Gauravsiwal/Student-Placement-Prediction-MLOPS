from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(title='placement predictor',version='v1')

model_path = r"D:\MLOPS\Proj3 MLPipeline+MLflow+Deploy\Steps\Instances\final_model.joblib"
prep_path = r"D:\MLOPS\Proj3 MLPipeline+MLflow+Deploy\Steps\Instances\scaler.joblib"

with open(model_path,'rb') as file:
    model = joblib.load(file)

with open(prep_path,'rb') as file:
    preprocessor = joblib.load(file)

class student_input(BaseModel):
    backlogs : int
    coding_skill_rating : int
    projects_completed : int
    hackathons_participated : int
    internships_completed : int
    aptitude_skill_rating : int
    cgpa : float
    twelfth_percentage : float
    tenth_percentage : float

@app.post("/predict")
def predict(data: student_input):
    input_data = pd.DataFrame([data.model_dump()])

    input_data_p = preprocessor.transform(input_data)
    prediction = model.predict(input_data_p)[0]
    return {"prediction":round(float(prediction),2)}

@app.get("/")
def health():
    return {"status":'App is running'}