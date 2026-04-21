import os
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, EmailStr
from sklearn.linear_model import LogisticRegression
from supabase import create_client, Client

app = FastAPI(title="Loan Approval Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Supabase client
def get_supabase() -> Client:
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise HTTPException(status_code=500, detail="Supabase credentials not configured")
    return create_client(url, key)


# Request/Response Models
class LoanApplicationRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100)
    email: str = Field(...)
    income: float = Field(..., gt=0, description="Annual income in USD")
    age: int = Field(..., ge=18, le=100)
    credit_score: int = Field(..., ge=300, le=850)
    loan_amount: float = Field(..., gt=0, description="Requested loan amount in USD")
    employment_status: str = Field(..., pattern="^(employed|self_employed|unemployed|retired)$")


class LoanPredictionResponse(BaseModel):
    id: str
    prediction: str
    approval_probability: float
    factors: dict


class ApplicationListResponse(BaseModel):
    applications: list
    total: int


# ML Model - Logistic Regression trained on synthetic data
def get_trained_model() -> LogisticRegression:
    """
    Create and return a pre-trained logistic regression model.
    In production, this would load a saved model from storage.
    Here we create a model trained on realistic loan approval patterns.
    """
    model = LogisticRegression(random_state=42)
    
    # Generate synthetic training data based on realistic loan approval factors
    np.random.seed(42)
    n_samples = 1000
    
    # Features: [normalized_income, age, normalized_credit_score, debt_to_income, employment_score]
    X_train = np.zeros((n_samples, 5))
    y_train = np.zeros(n_samples)
    
    for i in range(n_samples):
        income = np.random.uniform(20000, 200000)
        age = np.random.randint(18, 70)
        credit_score = np.random.randint(300, 850)
        loan_amount = np.random.uniform(5000, 500000)
        employment = np.random.choice([0.2, 0.5, 0.8, 1.0])  # unemployed, retired, self_employed, employed
        
        # Normalize features
        X_train[i, 0] = income / 200000  # Normalized income
        X_train[i, 1] = age / 100  # Normalized age
        X_train[i, 2] = (credit_score - 300) / 550  # Normalized credit score
        X_train[i, 3] = min(loan_amount / income, 10) / 10  # Debt to income ratio (capped)
        X_train[i, 4] = employment
        
        # Determine approval based on weighted factors
        score = (
            0.25 * X_train[i, 0] +  # Income weight
            0.10 * X_train[i, 1] +  # Age weight
            0.35 * X_train[i, 2] +  # Credit score weight (most important)
            -0.20 * X_train[i, 3] + # Debt to income (negative impact)
            0.10 * X_train[i, 4] +  # Employment status
            np.random.normal(0, 0.05)  # Random noise
        )
        
        y_train[i] = 1 if score > 0.35 else 0
    
    model.fit(X_train, y_train)
    return model


# Initialize model at startup
ml_model = get_trained_model()


def preprocess_application(app: LoanApplicationRequest) -> np.ndarray:
    """Convert application data to model features."""
    employment_scores = {
        "employed": 1.0,
        "self_employed": 0.8,
        "retired": 0.5,
        "unemployed": 0.2
    }
    
    features = np.array([[
        app.income / 200000,  # Normalized income
        app.age / 100,  # Normalized age
        (app.credit_score - 300) / 550,  # Normalized credit score
        min(app.loan_amount / app.income, 10) / 10,  # Debt to income ratio
        employment_scores[app.employment_status]  # Employment score
    ]])
    
    return features


def analyze_factors(app: LoanApplicationRequest, probability: float) -> dict:
    """Analyze which factors contributed to the prediction."""
    factors = {}
    
    # Credit Score Analysis
    if app.credit_score >= 750:
        factors["credit_score"] = {"impact": "positive", "message": "Excellent credit score"}
    elif app.credit_score >= 670:
        factors["credit_score"] = {"impact": "positive", "message": "Good credit score"}
    elif app.credit_score >= 580:
        factors["credit_score"] = {"impact": "neutral", "message": "Fair credit score"}
    else:
        factors["credit_score"] = {"impact": "negative", "message": "Poor credit score - consider improving before reapplying"}
    
    # Debt to Income Analysis
    dti = app.loan_amount / app.income
    if dti <= 0.3:
        factors["debt_to_income"] = {"impact": "positive", "message": "Healthy debt-to-income ratio"}
    elif dti <= 0.5:
        factors["debt_to_income"] = {"impact": "neutral", "message": "Moderate debt-to-income ratio"}
    else:
        factors["debt_to_income"] = {"impact": "negative", "message": "High debt-to-income ratio"}
    
    # Employment Analysis
    if app.employment_status == "employed":
        factors["employment"] = {"impact": "positive", "message": "Stable employment status"}
    elif app.employment_status == "self_employed":
        factors["employment"] = {"impact": "positive", "message": "Self-employed - may require additional documentation"}
    elif app.employment_status == "retired":
        factors["employment"] = {"impact": "neutral", "message": "Retired - income verification required"}
    else:
        factors["employment"] = {"impact": "negative", "message": "Unemployed - employment recommended before applying"}
    
    # Income Analysis
    if app.income >= 100000:
        factors["income"] = {"impact": "positive", "message": "Strong income level"}
    elif app.income >= 50000:
        factors["income"] = {"impact": "positive", "message": "Good income level"}
    elif app.income >= 30000:
        factors["income"] = {"impact": "neutral", "message": "Moderate income level"}
    else:
        factors["income"] = {"impact": "negative", "message": "Income may be insufficient for requested amount"}
    
    return factors


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "model": "logistic_regression"}


@app.post("/predict", response_model=LoanPredictionResponse)
async def predict_loan_approval(application: LoanApplicationRequest):
    """
    Submit a loan application and get an ML-powered approval prediction.
    """
    try:
        # Preprocess the application data
        features = preprocess_application(application)
        
        # Get prediction and probability
        prediction = ml_model.predict(features)[0]
        probability = ml_model.predict_proba(features)[0][1]  # Probability of approval
        
        result = "approved" if prediction == 1 else "rejected"
        
        # Analyze contributing factors
        factors = analyze_factors(application, probability)
        
        # Store in database
        supabase = get_supabase()
        db_result = supabase.table("loan_applications").insert({
            "full_name": application.full_name,
            "email": application.email,
            "income": float(application.income),
            "age": application.age,
            "credit_score": application.credit_score,
            "loan_amount": float(application.loan_amount),
            "employment_status": application.employment_status,
            "prediction_result": result,
            "approval_probability": float(round(probability, 4))
        }).execute()
        
        application_id = db_result.data[0]["id"]
        
        return LoanPredictionResponse(
            id=application_id,
            prediction=result,
            approval_probability=round(probability, 4),
            factors=factors
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/applications", response_model=ApplicationListResponse)
async def get_applications(limit: int = 10, offset: int = 0):
    """
    Retrieve recent loan applications and their predictions.
    """
    try:
        supabase = get_supabase()
        result = supabase.table("loan_applications") \
            .select("*") \
            .order("created_at", desc=True) \
            .range(offset, offset + limit - 1) \
            .execute()
        
        # Get total count
        count_result = supabase.table("loan_applications").select("id", count="exact").execute()
        total = count_result.count or 0
        
        return ApplicationListResponse(
            applications=result.data,
            total=total
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/applications/{application_id}")
async def get_application(application_id: str):
    """
    Retrieve a specific loan application by ID.
    """
    try:
        supabase = get_supabase()
        result = supabase.table("loan_applications") \
            .select("*") \
            .eq("id", application_id) \
            .single() \
            .execute()
        
        return result.data
        
    except Exception as e:
        raise HTTPException(status_code=404, detail="Application not found")
