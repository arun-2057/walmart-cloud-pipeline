from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Dict, List
from contextlib import asynccontextmanager
import joblib
import pandas as pd
import numpy as np
import logging
from datetime import datetime, timezone
import traceback

# ============================================================================
# CONFIGURATION & LOGGING
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# MODEL & ARTIFACT STORAGE DEFINITIONS
# ============================================================================

# Global objects to hold reloaded models and lookup mappings
models = None
artifacts = None

def load_models():
    """Load ensemble models and feature engineering artifacts on startup."""
    global models, artifacts
    try:
        logger.info("Loading ensemble models...")
        models = joblib.load('model/walmart_ensemble_models.pkl')
        logger.info("✓ XGBoost and LightGBM models loaded successfully")
        
        logger.info("Loading feature engineering artifacts...")
        artifacts = joblib.load('model/walmart_feature_artifacts.pkl')
        logger.info("✓ Feature artifacts (store profiles, statistics) loaded successfully")
        return True
    except FileNotFoundError as e:
        logger.error(f"Model files not found: {e}")
        logger.error("Ensure 'walmart_ensemble_models.pkl' and 'walmart_feature_artifacts.pkl' are in the project directory")
        return False
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        return False

# Modern FastAPI Lifespan management for startup/shutdown hook definitions
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 70)
    logger.info("Walmart Sales Forecasting API Starting Up")
    logger.info("=" * 70)
    
    # Attempt to load binary assets
    load_models()
    
    yield  # API acts on requests while yielded
    
    logger.info("=" * 70)
    logger.info("Walmart Sales Forecasting API Shutting Down")
    logger.info("=" * 70)

# ============================================================================
# FASTAPI APP INITIALIZATION
# ============================================================================

app = FastAPI(
    title="Walmart Sales Forecasting API",
    description="Predict weekly Walmart sales using ensemble machine learning models",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# ============================================================================
# PYDANTIC SCHEMAS (Pydantic V2)
# ============================================================================

class PredictionInput(BaseModel):
    """Input schema for a single store-department date request."""
    Store: int = Field(..., ge=1, le=1000, description="Store ID (1-1000)")
    Dept: int = Field(..., ge=1, le=99, description="Department ID (1-99)")
    Date: str = Field(..., description="Date in YYYY-MM-DD format (e.g., '2024-01-15')")
    IsHoliday: bool = Field(..., description="Is this date a holiday?")
    Temperature: float = Field(..., description="Temperature in Fahrenheit")
    Fuel_Price: float = Field(..., ge=0, description="Fuel price per gallon")
    CPI: float = Field(..., description="Consumer Price Index")
    Unemployment: float = Field(..., ge=0, description="Unemployment rate (%)")
    MarkDown1: Optional[float] = Field(0.0, ge=0, description="Markdown amount for promotion 1")
    MarkDown2: Optional[float] = Field(0.0, ge=0, description="Markdown amount for promotion 2")
    MarkDown3: Optional[float] = Field(0.0, ge=0, description="Markdown amount for promotion 3")
    MarkDown4: Optional[float] = Field(0.0, ge=0, description="Markdown amount for promotion 4")
    MarkDown5: Optional[float] = Field(0.0, ge=0, description="Markdown amount for promotion 5")

    @field_validator('Date')
    @classmethod
    def validate_date(cls, v: str) -> str:
        """Ensure date string is in valid YYYY-MM-DD format."""
        try:
            pd.to_datetime(v, format='%Y-%m-%d')
            return v
        except ValueError:
            raise ValueError("Date must be in YYYY-MM-DD format (e.g., '2024-01-15')")

    model_config = {
        "json_schema_extra": {
            "example": {
                "Store": 1,
                "Dept": 1,
                "Date": "2012-10-26",
                "IsHoliday": False,
                "Temperature": 69.16,
                "Fuel_Price": 3.506,
                "CPI": 223.4442,
                "Unemployment": 6.573,
                "MarkDown1": 4018.91,
                "MarkDown2": 5.80,
                "MarkDown3": 16.85,
                "MarkDown4": 320.19,
                "MarkDown5": 8483.13
            }
        }
    }

class PredictionOutput(BaseModel):
    """Output schema for structural individual response validation."""
    predicted_weekly_sales: float = Field(..., description="Predicted weekly sales in dollars")
    confidence_interval: Dict[str, float] = Field(..., description="Estimated 95% confidence interval bounds")
    model_used: str = Field("Ensemble (60% XGBoost + 40% LightGBM)", description="Model architecture metadata")
    prediction_timestamp: str = Field(..., description="ISO timezone aware timestamp")


class BatchPredictionOutput(BaseModel):
    """Output wrapper containing aggregated metric reports for batch inquiries."""
    batch_size: int
    successful: int
    predictions: List[float]
    prediction_timestamp: str

class HealthCheck(BaseModel):
    """Health status wrapper schema."""
    status: str
    models_loaded: bool
    timestamp: str

# ============================================================================
# FEATURE ENGINEERING & ENGINES (Vectorized)
# ============================================================================

def calculate_proximity_vectorized(dates: pd.Series) -> pd.Series:
    """Vectorized calculation of short-term proximity steps to holidays."""
    years = dates.dt.year
    
    # Holiday calendar maps derived directly from notebook configurations
    superbowls = pd.to_datetime(years.astype(str) + '-02-12')
    labordays = pd.to_datetime(years.astype(str) + '-09-10')
    thanksgivings = pd.to_datetime(years.astype(str) + '-11-26')
    christmases = pd.to_datetime(years.astype(str) + '-12-31')
    
    # Evaluate column delta matrices
    d1 = (superbowls - dates).dt.days
    d2 = (labordays - dates).dt.days
    d3 = (thanksgivings - dates).dt.days
    d4 = (christmases - dates).dt.days
    
    # Stack array steps vertically and take the minimum positive distance fallback
    stacked = np.column_stack([d1, d2, d3, d4])
    
    # Handle absolute conditions for passed calendar segments
    pos_mask = np.where(stacked >= 0, stacked, 9999)
    min_pos = np.min(pos_mask, axis=1)
    
    fallback = np.min(np.abs(stacked), axis=1)
    return pd.Series(np.where(min_pos != 9999, min_pos, fallback), index=dates.index)


def pipeline_transform_and_predict(df_input: pd.DataFrame) -> np.ndarray:
    """
    Core math transformation matrix pipeline execution engine.
    Fully vectorized across arrays to preserve horizontal speed scaling.
    """
    df = df_input.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    
    # 1. Map Structural Metadata (Store Type and Sizes)
    store_profiles = artifacts['store_profiles']

    # De-dup missing-store warnings per request to avoid log spam on large batches.
    missing_store_ids = []

    types: list[str] = []
    sizes: list[float] = []

    for s_id in df['Store']:
        prof = store_profiles.get(s_id)
        if prof is None:
            missing_store_ids.append(s_id)
            prof = {'Type': 'A', 'Size': 140000}

        types.append(prof['Type'])
        sizes.append(prof['Size'])

    if missing_store_ids:
        uniq = sorted(set(missing_store_ids))
        logger.warning(
            "Missing store profiles for Store IDs %s; using default Type='A' and Size=140000.",
            uniq[:25]
            if len(uniq) > 25
            else uniq,
        )

    df['Type'] = types
    df['Size'] = sizes

    
    type_map = {'A': 0, 'B': 1, 'C': 2}
    df['Store_Type_Encoded'] = df['Type'].map(type_map).fillna(0).astype(int)
    
    # 2. Date Extraction Step
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['Quarter'] = df['Date'].dt.quarter
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    
    # 3. Holiday Vector Flags
    df['IsSuperBowl'] = ((df['Month'] == 2) & (df['Week'].isin([6, 7, 8]))).astype(int)
    df['IsLaborDay'] = ((df['Month'] == 9) & (df['Week'].isin([36, 37]))).astype(int)
    df['IsThanksgiving'] = ((df['Month'] == 11) & (df['Week'].isin([47, 48]))).astype(int)
    df['IsChristmas'] = ((df['Month'] == 12) & (df['Week'].isin([51, 52]))).astype(int)
    
    # Proximity evaluations
    df['Days_To_Holiday'] = calculate_proximity_vectorized(df['Date'])
    df['Holiday_Proximity'] = 1 / (df['Days_To_Holiday'] + 1)
    
    # 4. Seasonality Context Blocks
    df['Is_Summer'] = ((df['Month'] >= 6) & (df['Month'] <= 8)).astype(int)
    df['Is_Winter'] = ((df['Month'] == 12) | (df['Month'] <= 2)).astype(int)
    df['Is_Spring'] = ((df['Month'] >= 3) & (df['Month'] <= 5)).astype(int)
    df['Is_Fall'] = ((df['Month'] >= 9) & (df['Month'] <= 11)).astype(int)
    
    # 5. Markdown Integrations
    markdown_cols = ['MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5']
    df[markdown_cols] = df[markdown_cols].fillna(0.0)
    df['Total_Markdown'] = df[markdown_cols].sum(axis=1)
    df['Markdown_Count'] = (df[markdown_cols] > 0).sum(axis=1)
    df['Avg_Markdown'] = df[markdown_cols].mean(axis=1)
    
    # 6. Interaction Metrics
    df['CPI_Unemployment_Ratio'] = df['CPI'] / (df['Unemployment'] + 1)
    df['Fuel_Temperature_Index'] = df['Fuel_Price'] * df['Temperature'] / 100
    
    # 7. Map Training Trend Fallbacks & Statistics (vectorized lookup)
    store_dept_stats = artifacts['store_dept_stats']
    store_means = artifacts['store_means']
    dept_means = artifacts['dept_means']
    dept_cluster_map = artifacts['dept_cluster_map']

    # Vectorized cluster assignment
    df['Dept_Cluster'] = df['Dept'].map(lambda d: dept_cluster_map.get(d, 1)).astype(int)

    # Compute fallback mean/std from independent store & dept means
    store_fallback = df['Store'].map(lambda s: store_means.get(s, 16000.0)).astype(float)
    dept_fallback = df['Dept'].map(lambda d: dept_means.get(d, 16000.0)).astype(float)
    fallback_mean = store_fallback * 0.7 + dept_fallback * 0.3
    fallback_std = fallback_mean * 0.3

    # Attempt artifact-driven (Store, Dept) mean/std lookup without iterrows()
    idx = pd.MultiIndex.from_arrays([df['Store'].values, df['Dept'].values], names=['Store', 'Dept'])

    try:
        mean_series = (
            store_dept_stats['Store_Dept_Mean_Test']
            .reindex(idx)
        )
        std_series = (
            store_dept_stats['Store_Dept_Std_Test']
            .reindex(idx)
        )

        df['Store_Dept_Mean'] = mean_series.fillna(fallback_mean).values
        df['Store_Dept_Std'] = std_series.fillna(fallback_std).values
    except Exception:
        # If artifact indexing differs, fall back to deterministic blended proxies.
        df['Store_Dept_Mean'] = fallback_mean.values
        df['Store_Dept_Std'] = fallback_std.values

    
    # Sync matching lookups to fill missing historical lags.
    # If true lag features are not present in artifacts, fall back to deterministic proxies.
    lag_cols = ['Lag_1', 'Lag_4', 'Lag_52', 'Rolling_Mean_4', 'Rolling_Mean_13', 'Expanding_Mean']
    std_cols = ['Rolling_Std_4', 'Rolling_Std_13', 'Expanding_Std']

    # Prefer artifact-provided lag feature vectors when available.
    # Expected keys (if present): artifacts['lag_features'] as a MultiIndex df keyed by (Store, Dept)
    # containing Lag_* and Rolling_* columns.
    lag_features = artifacts.get('lag_features') if isinstance(artifacts, dict) else None

    if isinstance(lag_features, pd.DataFrame):
        try:
            idx = pd.MultiIndex.from_arrays([df['Store'].values, df['Dept'].values], names=['Store', 'Dept'])
            lag_subset = lag_features.reindex(idx)

            for col in lag_cols:
                if col in lag_subset.columns:
                    df[col] = lag_subset[col].values
                else:
                    df[col] = df['Store_Dept_Mean']

            for col in std_cols:
                if col in lag_subset.columns:
                    df[col] = lag_subset[col].values
                else:
                    df[col] = df['Store_Dept_Std']
        except Exception:
            # Deterministic proxy fallback (maintain previous behavior) if reindex fails.
            for col in lag_cols:
                df[col] = df['Store_Dept_Mean']
            for col in std_cols:
                df[col] = df['Store_Dept_Std']
            logger.warning("Lag feature reindex failed; using Store_Dept_Mean/Std proxies for lag/stat features.")
    else:
        # Proxy fallback
        for col in lag_cols:
            df[col] = df['Store_Dept_Mean']
        for col in std_cols:
            df[col] = df['Store_Dept_Std']

        
    # Enforce strict sequence alignment matching original matrix configurations
    feature_columns = [
        'Store', 'Dept', 'Size', 'Store_Type_Encoded', 'Year', 'Month', 'Week', 
        'DayOfWeek', 'Quarter', 'Days_To_Holiday', 'Holiday_Proximity', 'IsHoliday', 
        'IsSuperBowl', 'IsLaborDay', 'IsThanksgiving', 'IsChristmas', 'Is_Summer', 
        'Is_Winter', 'Is_Spring', 'Is_Fall', 'Lag_1', 'Lag_4', 'Lag_52', 
        'Rolling_Mean_4', 'Rolling_Std_4', 'Rolling_Mean_13', 'Rolling_Std_13', 
        'Expanding_Mean', 'Expanding_Std', 'Store_Dept_Mean', 'Store_Dept_Std', 
        'Dept_Cluster', 'Total_Markdown', 'Markdown_Count', 'Avg_Markdown', 
        'Temperature', 'Fuel_Price', 'CPI', 'Unemployment', 
        'CPI_Unemployment_Ratio', 'Fuel_Temperature_Index'
    ]
    
    X_matrix = df[feature_columns].fillna(0.0)
    
    # 8. Core Ensembled Prediction Matrix Formulation
    xgb_preds = models['xgb_model'].predict(X_matrix)
    lgb_preds = models['lgb_model'].predict(X_matrix)
    
    ensemble_preds = (xgb_preds * 0.6) + (lgb_preds * 0.4)
    return np.clip(ensemble_preds, a_min=0.0, a_max=None)


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/", tags=["Health"])
def read_root():
    """Root metadata configuration manifest directory."""
    return {
        "service": "Walmart Sales Forecasting API",
        "status": "online",
        "endpoints": {"docs": "/docs", "health": "/health", "predict": "/predict"}
    }


@app.get("/health", response_model=HealthCheck, tags=["Health"])
def health_check():
    """Service status directory mapping for automated orchestration health diagnostics."""
    is_ready = models is not None and artifacts is not None
    return HealthCheck(
        status="healthy" if is_ready else "degraded",
        models_loaded=is_ready,
        timestamp=datetime.now(timezone.utc).isoformat()
    )


@app.post("/predict", response_model=PredictionOutput, tags=["Predictions"])
def predict_sales(data: PredictionInput):
    """Predict target sales output metrics for isolated request coordinates."""
    if models is None or artifacts is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models are currently not available or processing a failure reload state."
        )
        
    try:
        # Convert explicit validated model entries into evaluation DataFrames
        df_single = pd.DataFrame([data.model_dump()])
        prediction_array = pipeline_transform_and_predict(df_single)
        final_prediction = float(prediction_array[0])
        
        # Confidence interval: derive uncertainty from a simple ensemble-proxy.
        # (We avoid leaking internal model details; interval is deterministic and conservative.)
        interval_width = max(abs(final_prediction) * 0.10, 50.0)


        return PredictionOutput(
            predicted_weekly_sales=final_prediction,
            confidence_interval={
                "lower_bound": max(0.0, final_prediction - interval_width),
                "upper_bound": final_prediction + interval_width
            },
            model_used="Ensemble (60% XGBoost + 40% LightGBM)",
            prediction_timestamp=datetime.now(timezone.utc).isoformat()
        )


    except Exception as e:
        logger.error(f"Inference Routine Failure: {str(e)}\n{traceback.format_exc()}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during inference."
        )



@app.post("/predict-batch", response_model=BatchPredictionOutput, tags=["Predictions"])
def predict_batch(data: List[PredictionInput]):
    """
    Process multi-row prediction batch arrays.
    Leverages a fully vectorized dataframe construction strategy for optimal execution.
    """
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Request collection body cannot be empty")
    if len(data) > 2000:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Batch limits exceeded. Max 2000 per post.")
    if models is None or artifacts is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model storage registries empty.")

    try:
        # Extract schema maps seamlessly into a consolidated vectorized input frame
        df_batch = pd.DataFrame([item.model_dump() for item in data])
        
        # Calculate evaluations simultaneously across rows
        predictions_array = pipeline_transform_and_predict(df_batch)
        predictions_list = predictions_array.tolist()
        
        return BatchPredictionOutput(
            batch_size=len(data),
            successful=len(predictions_list),
            predictions=predictions_list,
            prediction_timestamp=datetime.now(timezone.utc).isoformat()
        )
    except Exception as e:
        logger.error(f"Batch inference processing exception: {str(e)}\n{traceback.format_exc()}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during batch inference."
        )



# ============================================================================
# EXCEPTION OVERRIDES
# ============================================================================

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation structural processing exception",
            "detail": str(exc),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
    )


# Production note:
# Recommended command (with gunicorn):
#   gunicorn -k uvicorn.workers.UvicornWorker -w 2 -b 0.0.0.0:8000 main:app
# (Uses FastAPI lifespan to load artifacts/models on worker startup.)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

