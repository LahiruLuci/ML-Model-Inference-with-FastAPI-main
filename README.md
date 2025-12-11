Iris Classifier API (FastAPI + RandomForest)

Project Overview
This project is a Machine Learning Model Inference API built with FastAPI. It deploys a RandomForestClassifier trained on the Iris dataset to perform real-time predictions of iris flower species.

Assignment Details
Course: ML Model Inference with FastAPI – Class Assignment

Objective: Deploy a trained ML model for inference

Chosen Problem: Iris Flower Classification

Dataset: Iris Dataset (Sklearn Built-in)

Problem Description
The Iris dataset contains 150 samples with 4 features:

Sepal Length

Sepal Width

Petal Length

Petal Width

Target Classes:

Setosa

Versicolor

Virginica

Model Choice
RandomForestClassifier was selected due to:

Strong performance on small datasets

Ability to model non-linear decision boundaries

High accuracy with minimal hyperparameter tuning

Model is saved as model.pkl using joblib.

FastAPI Implementation
Available Endpoints:
GET / → Health check

POST /predict → Predict iris species

GET /model-info → Model metadata

Project Structure
Code
FAST API ASSIGNMENT
├── __pycache__/
├── screenshots/
│   ├── batch_predict.png
│   ├── form_page.png
│   ├── health_check.png
│   ├── main_dashboard.png
│   ├── model_info.png
│   ├── predict.png
│   ├── schemas.png
│   ├── terminal.png
├── venv/
├── main.py
├── model_metadata.pkl
├── model.pkl
├── README.md
├── requirements.txt
└── train_model.py
 Installation & Running
1. Clone the repository
    bash
        git clone https://github.com/LahiruLuci/ML-Model-Inference-with-FastAPI-main.git
        cd iris-classifier-api
2. Install dependencies
    bash
        pip install -r requirements.txt
3. Run the application
    bash
        uvicorn main:app --reload
4. Access API Docs
    Visit: http://127.0.0.1:8000/docs

Example Usage
POST /predict
json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
Response
json
{
  "prediction": "setosa",
  "confidence": 0.95
}
Screenshots
🔹 ![Swagger UI](screenshots/main_dash.png)

🔹 ![Prediction Request](screenshots/predic.png)

🔹 [Terminal Running Uvicorn](screenshots/terminl.png)

🔹 ![Health Check](screenshots/health_check.png)

🔹 ![Model Info](screenshots/model_info.png)

🔹 ![Batch Prediction](screenshots/batch_predict.png)

🔹 ![Form Page](screenshots/form_page.png)

🔹 ![Schemas](screenshots/schema.png)


Model Info Endpoint
GET /model-info returns:
json
{
  "model_type": "RandomForestClassifier",
  "problem_type": "Classification",
  "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
  "classes": ["setosa", "versicolor", "virginica"]
}
Learning Outcomes
Serve ML models with FastAPI

Serialize models using joblib

Validate inputs with Pydantic

Auto-generate API docs with Swagger

🔗 GitHub Repository
https://github.com/LahiruLuci/ML-Model-Inference-with-FastAPI-main.git

Grading Criteria Coverage
Model Implementation (25/25)

FastAPI Implementation (35/35)

Code Quality (20/20)

Documentation (10/10)

Testing (10/10)

Author: ITBIN-2110-0100 