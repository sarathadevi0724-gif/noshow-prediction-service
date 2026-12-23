# Medical Appointment No-Show Prediction System

## 1. Project Overview

This project develops a machine learning system to predict whether a patient is likely to miss a scheduled medical appointment.

The application uses booking-time information to estimate no-show probability and categorizes the risk as Low, Medium, or High.

## 2. Assignment Information

- **Assignment:** AI-OPS-O1
- **Project:** Flagging Likely No-Shows at Booking Time: A Deployed Prediction Service
- **Level:** Core
- **Application:** VitaCare Clinics – Medical Appointment No-Show Prediction

## 3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Logistic Regression
- FastAPI
- Streamlit
- Docker and Docker Compose
- Pytest
- GitHub Actions

## 4. Machine Learning Model

A Logistic Regression classifier is trained using a preprocessing pipeline.

### Features

- Gender
- Age
- Neighbourhood
- Scholarship
- Hypertension
- Diabetes
- Alcoholism
- Handicap
- Waiting days
- Appointment weekday
- Appointment month

Patient identifiers and future information are excluded from model inputs.

### Model Evaluation

The training script calculates:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Evaluation results are saved in `metrics.json`.

## 5. Application Features

- Predicts the likelihood of a missed appointment.
- Displays no-show probability.
- Classifies risk into Low, Medium, or High.
- Validates patient age and appointment dates.
- Calculates waiting days inside the API.

### Risk Classification

- Low: Probability below 0.30
- Medium: Probability from 0.30 to below 0.60
- High: Probability of 0.60 or above

The prediction threshold is 0.50.

## 6. Project Structure

```text
noshow-prediction-service/
│
├── app.py
├── streamlit_app.py
├── train.py
├── metrics.json
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── README.md
│
├── models/
│   └── noshow_model.pkl
│
├── tests/
│   └── test_app.py
│
└── .github/
    └── workflows/
        └── ci.yml
```

## 7. Installation and Execution

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd noshow-prediction-service
```
https://github.com/sarathadevi0724-gif

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
pip install pytest httpx
```

### Step 3: Start the FastAPI service

```bash
uvicorn app:app --reload
```

API documentation:

http://localhost:8000/docs

### Step 4: Start the Streamlit application

Open another terminal and run:

```bash
streamlit run streamlit_app.py
```

Application URL:

http://localhost:8501

## 8. Docker Deployment

Build and start the application:

```bash
docker compose up -d --build
```

Access the application:

- Streamlit: http://localhost:8501
- FastAPI: http://localhost:8000
- API documentation: http://localhost:8000/docs

Stop the containers:

```bash
docker compose down
```

## 9. Testing

Run the automated tests:

```bash
python -m pytest tests/ -v
```

The tests cover:

- API health endpoint
- Prediction endpoint
- Invalid age validation
- Invalid appointment date validation

## 10. Continuous Integration

GitHub Actions automatically executes the test suite when code is pushed or a pull request is created for the main or master branch.

Workflow location:

`.github/workflows/ci.yml`

## 11. Limitations

- Predictions are estimates and are not guarantees of patient attendance.
- Model performance depends on the training dataset.
- The model should be evaluated periodically using new data.
- The application is a decision-support tool and does not replace clinic staff decisions.
- The original dataset must be available in the project root when retraining the model, using the filename expected by `train.py`.

## 12. Deliverables

- Python model training pipeline
- Saved machine learning model
- FastAPI prediction service
- Streamlit user interface
- Docker configuration
- Pytest test suite
- GitHub Actions CI workflow
- Project documentation
