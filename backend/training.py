import os
import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from joblib import dump

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    recall_score
)


def train_model():
    try:
        #load environment variables fromthe .env file
        load_dotenv()

        PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT")).resolve()

        DATASET_PATH = PROJECT_ROOT / os.getenv("DATASET_DIR") /os.getenv("DATASET_NAME")
        MODEL_PATH = PROJECT_ROOT / os.getenv("MODEL_DIR") /os.getenv("MODEL_NAME")
        LOG_PATH = PROJECT_ROOT / os.getenv("LOG_DIR") /os.getenv("LOG_NAME")

        RANDOM_STATE = int(os.getenv("RANDOM_STATE"))
        TEST_SIZE = float(os.getenv("TEST_SIZE"))
        TARGET_COL = os.getenv("TARGET_COL")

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

        #load dataset
        df = pd.read_csv(DATASET_PATH)
        logging.info(f"Dataset with shape {df.shape} has been loaded from {DATASET_PATH}")

        #Separate features and target variable
        X = df.drop(columns=[TARGET_COL])
        y = df[TARGET_COL]

        #creating a signature for each feature row to prevent duplicate leakage to test set
        row_signature = pd.util.hash_pandas_object(X , index=False)

        #split dataset into train and test sets using GroupShuffleSplit
        gss = GroupShuffleSplit(
            n_splits=1,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE
        )

        train_idx, test_idx = next(gss.split(X, y, groups=row_signature))

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        logging.info(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")

        #train with with StandardScaler and RandomForestClassifier
        #using best parameters from hyperparameter tuning in notebook

        best_rfc = RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            bootstrap=True,
            ccp_alpha=0.0017,
            n_estimators=1119,
            max_depth=5,
            min_samples_split=30,
            min_samples_leaf=11,
            max_features='sqrt',

        )

        #create a pipeline with StandardScaler and RandomForestClassifier
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', best_rfc)
        ])

        #fit the pipeline on the training data
        pipeline.fit(X_train, y_train)
        logging.info("Model training completed.")

        #model evaluation

        y_train_pred = pipeline.predict(X_train)
        y_test_pred = pipeline.predict(X_test)

        accuracy_train = accuracy_score(y_train, y_train_pred)
        accuracy_test = accuracy_score(y_test, y_test_pred)

        recall_train = recall_score(y_train, y_train_pred)
        recall_test = recall_score(y_test, y_test_pred)

        f1_train = f1_score(y_train, y_train_pred)
        f1_test = f1_score(y_test, y_test_pred)

        logging.info(f"Train Accuracy: {accuracy_train:.3f} | Test Accuracy: {accuracy_test:.3f}")
        logging.info(f"Train Recall: {recall_train:.3f} | Test Recall: {recall_test:.3f}")
        logging.info(f"Train F1-Score: {f1_train:.3f} | Test F1-Score: {f1_test:.3f}")

        logging.info("Classification Report for Train Set:")
        logging.info("\n" + classification_report(y_train, y_train_pred))

        logging.info("Classification Report for Test Set:")
        logging.info("\n" + classification_report(y_test, y_test_pred))

        #save the trained model
        dump(pipeline, MODEL_PATH)
        logging.info(f"Trained model saved at {MODEL_PATH}")


    except Exception as e:
        print(f"Training failed: {e}")
        logging.exception(f"Error loading environment variables: {e}")
        raise

if __name__=="__main__":
    train_model()

