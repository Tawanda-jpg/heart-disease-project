import os
import logging
from dotenv import load_dotenv

from pathlib import Path
import pandas as pd
from joblib import load 

load_dotenv()

PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT")).resolve()

MODEL_PATH = PROJECT_ROOT / os.getenv("MODEL_DIR") / os.getenv("MODEL_NAME")
LOG_PATH = PROJECT_ROOT / os.getenv("LOG_DIR") / os.getenv("LOG_NAME")

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            handlers=[
                logging.FileHandler(LOG_PATH),
                logging.StreamHandler()
            ]
        )

#loading our model 
model = load(MODEL_PATH)
logging.info(f"ML Model has been loaded from {MODEL_PATH}")



def predict(input_data : dict):

    df = pd.DataFrame([input_data])

    #get the predicted class for the input data
    prediction = int(model.predict(df)[0])

    #get out predicted probabilities for each class
    probability = model.predict_proba(df)[0][1] 

    logging.info(f"Model Provided Prediction:{prediction} ,with probability: {probability}")

    return{
        "prediction":prediction,
        "probability":probability
    }