from fastapi import FastAPI, HTTPException, Form
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib
import numpy as np
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load model and metadata on startup
model = joblib.load("model.pkl")
metadata = joblib.load("model_metadata.pkl")

# FastAPI app
app = FastAPI(title="Iris Classifier API", description="API to classify Iris flowers")

# Input schema (single)
class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Output schema
class PredictionOutput(BaseModel):
    prediction: str
    confidence: float = None

# Input schema (batch)
class BatchInput(BaseModel):
    samples: list[PredictionInput]

# Health check
@app.get("/")
def health_check():
    return {"status": "healthy", "message": "ML Model API is running"}

# Single prediction
@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        features = np.array([[
            input_data.sepal_length,
            input_data.sepal_width,
            input_data.petal_length,
            input_data.petal_width
        ]])

        prediction = model.predict(features)[0]
        proba = model.predict_proba(features).max()

        logger.info(f"Prediction: {input_data.dict()} -> {metadata['target_names'][prediction]}")

        return PredictionOutput(
            prediction=metadata["target_names"][prediction],
            confidence=float(proba)
        )
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))

# Batch prediction
@app.post("/batch-predict")
def batch_predict(batch: BatchInput):
    try:
        features = np.array([
            [s.sepal_length, s.sepal_width, s.petal_length, s.petal_width]
            for s in batch.samples
        ])

        predictions = model.predict(features)
        probas = model.predict_proba(features).max(axis=1)

        results = [
            {"prediction": metadata["target_names"][pred], "confidence": float(p)}
            for pred, p in zip(predictions, probas)
        ]

        logger.info(f"Batch prediction: {len(batch.samples)} samples processed")

        return {"results": results}
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))

# Model info
@app.get("/model-info")
def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "problem_type": "classification",
        "features": metadata["features"],
        "target_names": metadata["target_names"],
        "accuracy": metadata["accuracy"]
    }

# Simple HTML form for testing
@app.get("/form", response_class=HTMLResponse)
def form_page():
    html_content = """
    <html>
        <body>
            <h2>Iris Classifier Test Form</h2>
            <form action="/predict" method="post">
                Sepal Length: <input type="number" step="0.1" name="sepal_length"><br>
                Sepal Width: <input type="number" step="0.1" name="sepal_width"><br>
                Petal Length: <input type="number" step="0.1" name="petal_length"><br>
                Petal Width: <input type="number" step="0.1" name="petal_width"><br>
                <input type="submit" value="Predict">
            </form>
        </body>
    </html>
    """
    return HTMLResponse(content=html_content)
# Run the FastAPI app with: uvicorn main:app --reload
# Ensure you have the model.pkl and model_metadata.pkl files in the same directory as this script.      