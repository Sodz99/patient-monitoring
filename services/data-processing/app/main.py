"""
Data Processing Service - FastAPI
Converts manual vital signs input to vector embeddings for similarity search
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import List, Dict, Optional
import numpy as np
import logging
from datetime import datetime
import sys
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Add parent directories to path for imports
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

try:
    from scripts.embedding_generation import VitalSignsEmbedding
except ImportError:
    # Fallback to a simple embedding class if the import fails
    class VitalSignsEmbedding:
        def __init__(self, input_dims=5, output_dims=128):
            self.input_dims = input_dims
            self.output_dims = output_dims
        
        def load_model(self, path):
            pass
        
        def generate_embedding(self, vitals):
            import numpy as np
            return np.random.randn(self.output_dims)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Data Processing Service",
    description="Convert vital signs to vector embeddings for clinical intelligence",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global embedding generator
embedding_generator = None

class VitalSignsInput(BaseModel):
    """Input model for vital signs data"""
    heart_rate: float = Field(..., ge=30, le=200, description="Heart rate in bpm")
    systolic_bp: float = Field(..., ge=60, le=250, description="Systolic blood pressure in mmHg")
    diastolic_bp: float = Field(..., ge=30, le=150, description="Diastolic blood pressure in mmHg")
    temperature: float = Field(..., ge=32, le=42, description="Temperature in Celsius")
    spo2: float = Field(..., ge=60, le=100, description="Oxygen saturation percentage")
    respiratory_rate: float = Field(..., ge=8, le=40, description="Respiratory rate per minute")

    # Optional temporal context
    measurement_time: Optional[str] = Field(None, description="ISO timestamp of measurement")
    duration_hours: float = Field(6, ge=1, le=24, description="Time window duration in hours")

    @validator('systolic_bp', 'diastolic_bp')
    def validate_blood_pressure(cls, v, values):
        """Validate blood pressure readings"""
        if 'systolic_bp' in values and v > values['systolic_bp'] and 'diastolic' in str(cls):
            raise ValueError('Diastolic BP cannot be higher than systolic BP')
        return v

class VitalSignsSequence(BaseModel):
    """Input model for time series of vital signs"""
    sequence: List[VitalSignsInput] = Field(..., min_items=2, description="Time series of vital signs")
    patient_context: Optional[Dict] = Field(None, description="Additional patient context")

class EmbeddingResponse(BaseModel):
    """Response model for embeddings"""
    embedding: List[float] = Field(..., description="Vector embedding of vital signs pattern")
    dimensions: int = Field(..., description="Embedding dimensions")
    processing_info: Dict = Field(..., description="Processing metadata")

class StatisticalFeatures(BaseModel):
    """Statistical features extracted from vital signs"""
    mean_values: Dict[str, float]
    std_values: Dict[str, float]
    trends: Dict[str, str]
    clinical_flags: List[str]

class ProcessingStatus(BaseModel):
    """Processing status response"""
    status: str
    message: str
    timestamp: str

@app.on_event("startup")
async def startup_event():
    """Initialize embedding generator on startup"""
    global embedding_generator

    try:
        logger.info("Initializing embedding generator...")

        # Check if trained model exists
        model_path = os.getenv("MODEL_PATH", "../../datasets/embedded_mimic_cases_model.pt")

        if os.path.exists(model_path):
            logger.info("Loading pre-trained model...")
            embedding_generator = VitalSignsEmbedding(
                input_dims=5,
                output_dims=128
            )
            embedding_generator.load_model(model_path)
            logger.info("Pre-trained model loaded successfully")
        else:
            logger.warning("No pre-trained model found. Service will use default initialization.")
            embedding_generator = VitalSignsEmbedding(
                input_dims=5,
                output_dims=128
            )

    except Exception as e:
        logger.error(f"Failed to initialize embedding generator: {e}")
        embedding_generator = None

@app.get("/health", response_model=ProcessingStatus)
async def health_check():
    """Service health check endpoint"""
    status = "healthy" if embedding_generator is not None else "unhealthy"
    message = "Data processing service is operational" if status == "healthy" else "Embedding generator not initialized"

    return ProcessingStatus(
        status=status,
        message=message,
        timestamp=datetime.now().isoformat()
    )

@app.post("/process/vitals", response_model=EmbeddingResponse)
async def process_vital_signs(vitals: VitalSignsInput):
    """
    Convert single vital signs measurement to embedding
    """
    if embedding_generator is None:
        raise HTTPException(status_code=503, detail="Embedding generator not initialized")

    try:
        logger.info("Processing single vital signs measurement")

        # Convert to time series format
        vital_sequence = [vitals]
        embedding = await _generate_embedding_from_sequence(vital_sequence)

        processing_info = {
            "input_type": "single_measurement",
            "sequence_length": 1,
            "processing_time": datetime.now().isoformat(),
            "clinical_validation": _validate_clinical_ranges(vitals)
        }

        # Ensure embedding is a flat list
        if isinstance(embedding, np.ndarray):
            embedding_list = embedding.flatten().tolist()
        else:
            embedding_list = list(embedding)
        
        return EmbeddingResponse(
            embedding=embedding_list,
            dimensions=len(embedding_list),
            processing_info=processing_info
        )

    except Exception as e:
        logger.error(f"Error processing vital signs: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.post("/process/sequence", response_model=EmbeddingResponse)
async def process_vital_signs_sequence(sequence_data: VitalSignsSequence):
    """
    Convert time series of vital signs to embedding
    """
    if embedding_generator is None:
        raise HTTPException(status_code=503, detail="Embedding generator not initialized")

    try:
        logger.info(f"Processing vital signs sequence of length {len(sequence_data.sequence)}")

        # Generate embedding from sequence
        embedding = await _generate_embedding_from_sequence(sequence_data.sequence)

        # Extract statistical features
        stats = _extract_statistical_features(sequence_data.sequence)

        processing_info = {
            "input_type": "time_series",
            "sequence_length": len(sequence_data.sequence),
            "processing_time": datetime.now().isoformat(),
            "statistical_features": stats,
            "patient_context": sequence_data.patient_context
        }

        # Ensure embedding is a flat list
        if isinstance(embedding, np.ndarray):
            embedding_list = embedding.flatten().tolist()
        else:
            embedding_list = list(embedding)
        
        return EmbeddingResponse(
            embedding=embedding_list,
            dimensions=len(embedding_list),
            processing_info=processing_info
        )

    except Exception as e:
        logger.error(f"Error processing vital signs sequence: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.post("/process/features", response_model=StatisticalFeatures)
async def extract_statistical_features(sequence_data: VitalSignsSequence):
    """
    Extract statistical features from vital signs without generating embeddings
    """
    try:
        logger.info("Extracting statistical features from vital signs")

        features = _extract_statistical_features(sequence_data.sequence)
        clinical_flags = _identify_clinical_flags(sequence_data.sequence)

        return StatisticalFeatures(
            mean_values=features["means"],
            std_values=features["stds"],
            trends=features["trends"],
            clinical_flags=clinical_flags
        )

    except Exception as e:
        logger.error(f"Error extracting features: {e}")
        raise HTTPException(status_code=500, detail=f"Feature extraction failed: {str(e)}")

async def _generate_embedding_from_sequence(vital_sequence: List[VitalSignsInput]) -> np.ndarray:
    """Generate embedding from vital signs sequence"""

    # Convert to time series matrix format
    time_series_matrix = _convert_to_time_series_matrix(vital_sequence)

    if hasattr(embedding_generator, 'model') and embedding_generator.model is not None:
        # Use trained model
        embeddings = embedding_generator.generate_embeddings(np.array([time_series_matrix]))
        # Ensure we return a flat 128-dimensional array
        flat_embedding = embeddings.flatten()
        # If the flattened embedding has more than 128 dimensions, take only the first 128
        if len(flat_embedding) > 128:
            flat_embedding = flat_embedding[:128]
        return flat_embedding.astype(float)
    else:
        # Fallback: create embedding from statistical features
        logger.warning("Using fallback embedding generation")
        return _create_fallback_embedding(vital_sequence)

def _convert_to_time_series_matrix(vital_sequence: List[VitalSignsInput]) -> np.ndarray:
    """Convert vital signs sequence to matrix format"""

    vital_order = ['heart_rate', 'systolic_bp', 'temperature', 'spo2', 'respiratory_rate']
    matrix = np.zeros((len(vital_sequence), len(vital_order)))

    for i, vitals in enumerate(vital_sequence):
        vitals_dict = vitals.dict()
        for j, vital_name in enumerate(vital_order):
            value = vitals_dict[vital_name]
            # Normalize value
            normalized_value = _normalize_vital_sign(value, vital_name)
            matrix[i, j] = normalized_value

    return matrix

def _normalize_vital_sign(value: float, vital_name: str) -> float:
    """Normalize vital signs to standard ranges"""

    normalization_ranges = {
        'heart_rate': (60, 100),
        'systolic_bp': (90, 140),
        'temperature': (36, 37.5),
        'spo2': (95, 100),
        'respiratory_rate': (12, 20)
    }

    if vital_name in normalization_ranges:
        min_val, max_val = normalization_ranges[vital_name]
        normalized = (value - min_val) / (max_val - min_val)
        return max(0, min(1, normalized))  # Clip to [0, 1]
    else:
        return 0.5  # Default value

def _create_fallback_embedding(vital_sequence: List[VitalSignsInput]) -> np.ndarray:
    """Create embedding when trained model is not available"""

    # Extract statistical features and create simple embedding
    features = _extract_statistical_features(vital_sequence)

    # Create 128-dimensional embedding from features
    embedding_components = []

    # Add normalized means
    for vital in ['heart_rate', 'systolic_bp', 'temperature', 'spo2', 'respiratory_rate']:
        embedding_components.append(features["means"].get(vital, 0.5))

    # Add normalized standard deviations
    for vital in ['heart_rate', 'systolic_bp', 'temperature', 'spo2', 'respiratory_rate']:
        embedding_components.append(features["stds"].get(vital, 0.1))

    # Add trend indicators
    trend_values = {"increasing": 0.8, "decreasing": 0.2, "stable": 0.5}
    for vital in ['heart_rate', 'systolic_bp', 'temperature', 'spo2', 'respiratory_rate']:
        trend = features["trends"].get(vital, "stable")
        embedding_components.append(trend_values[trend])

    # Pad to exactly 128 dimensions for consistent ChromaDB compatibility
    target_dims = 128
    while len(embedding_components) < target_dims:
        # Add small random values to fill remaining dimensions
        embedding_components.append(np.random.normal(0, 0.1))

    return np.array(embedding_components[:target_dims])

def _extract_statistical_features(vital_sequence: List[VitalSignsInput]) -> Dict:
    """Extract statistical features from vital signs sequence"""

    # Convert to arrays
    vitals_arrays = {}
    vital_names = ['heart_rate', 'systolic_bp', 'diastolic_bp', 'temperature', 'spo2', 'respiratory_rate']

    for vital_name in vital_names:
        values = [getattr(v, vital_name) for v in vital_sequence]
        vitals_arrays[vital_name] = np.array(values)
    
    # Calculate means and standard deviations
    means = {}
    stds = {}
    trends = {}
    
    for vital_name, values in vitals_arrays.items():
        means[vital_name] = float(np.mean(values))
        stds[vital_name] = float(np.std(values)) if len(values) > 1 else 0.0
        
        # Determine trend
        if len(values) > 1:
            if values[-1] > values[0] * 1.1:
                trends[vital_name] = "increasing"
            elif values[-1] < values[0] * 0.9:
                trends[vital_name] = "decreasing"
            else:
                trends[vital_name] = "stable"
        else:
            trends[vital_name] = "stable"
    
    return {
        "means": means,
        "stds": stds,
        "trends": trends
    }

def _validate_clinical_ranges(vitals: VitalSignsInput) -> Dict[str, str]:
    """Validate vital signs against clinical ranges"""
    flags = {}
    
    if vitals.heart_rate > 100:
        flags["heart_rate"] = "tachycardia"
    elif vitals.heart_rate < 60:
        flags["heart_rate"] = "bradycardia"
    else:
        flags["heart_rate"] = "normal"
    
    if vitals.systolic_bp > 140:
        flags["blood_pressure"] = "hypertension"
    elif vitals.systolic_bp < 90:
        flags["blood_pressure"] = "hypotension"
    else:
        flags["blood_pressure"] = "normal"
    
    if vitals.temperature > 38:
        flags["temperature"] = "fever"
    elif vitals.temperature < 36:
        flags["temperature"] = "hypothermia"
    else:
        flags["temperature"] = "normal"
    
    if vitals.spo2 < 95:
        flags["oxygen"] = "hypoxia"
    else:
        flags["oxygen"] = "normal"
    
    if vitals.respiratory_rate > 20:
        flags["respiration"] = "tachypnea"
    elif vitals.respiratory_rate < 12:
        flags["respiration"] = "bradypnea"
    else:
        flags["respiration"] = "normal"
    
    return flags

def _identify_clinical_flags(vital_sequence: List[VitalSignsInput]) -> List[str]:
    """Identify clinical flags from vital signs sequence"""
    flags = []
    
    # Check each vital sign in sequence
    for vitals in vital_sequence:
        vital_flags = _validate_clinical_ranges(vitals)
        for key, value in vital_flags.items():
            if value != "normal" and value not in flags:
                flags.append(value)
    
    return flags

    # Calculate statistics
    means = {name: float(np.mean(arr)) for name, arr in vitals_arrays.items()}
    stds = {name: float(np.std(arr)) for name, arr in vitals_arrays.items()}

    # Calculate trends
    trends = {}
    for name, arr in vitals_arrays.items():
        if len(arr) >= 2:
            slope = np.polyfit(range(len(arr)), arr, 1)[0]
            if abs(slope) < 0.1:  # Threshold for stable
                trends[name] = "stable"
            elif slope > 0:
                trends[name] = "increasing"
            else:
                trends[name] = "decreasing"
        else:
            trends[name] = "stable"

    return {
        "means": means,
        "stds": stds,
        "trends": trends
    }

def _validate_clinical_ranges(vitals: VitalSignsInput) -> Dict:
    """Validate vital signs against clinical ranges"""

    normal_ranges = {
        'heart_rate': (60, 100),
        'systolic_bp': (90, 140),
        'diastolic_bp': (60, 90),
        'temperature': (36, 37.5),
        'spo2': (95, 100),
        'respiratory_rate': (12, 20)
    }

    validation = {}
    vitals_dict = vitals.dict()

    for vital_name, (min_val, max_val) in normal_ranges.items():
        value = vitals_dict[vital_name]
        if value < min_val:
            validation[vital_name] = "below_normal"
        elif value > max_val:
            validation[vital_name] = "above_normal"
        else:
            validation[vital_name] = "normal"

    return validation

def _identify_clinical_flags(vital_sequence: List[VitalSignsInput]) -> List[str]:
    """Identify clinical warning flags from vital signs"""

    flags = []

    # Get latest vitals
    if not vital_sequence:
        return flags

    latest = vital_sequence[-1]

    # Check for critical values
    if latest.heart_rate > 120:
        flags.append("tachycardia")
    elif latest.heart_rate < 50:
        flags.append("bradycardia")

    if latest.systolic_bp < 90:
        flags.append("hypotension")
    elif latest.systolic_bp > 180:
        flags.append("hypertensive_crisis")

    if latest.spo2 < 90:
        flags.append("hypoxemia")

    if latest.temperature > 38.5:
        flags.append("fever")
    elif latest.temperature < 35:
        flags.append("hypothermia")

    if latest.respiratory_rate > 24:
        flags.append("tachypnea")
    elif latest.respiratory_rate < 10:
        flags.append("bradypnea")

    # Check for deterioration patterns
    if len(vital_sequence) >= 2:
        features = _extract_statistical_features(vital_sequence)

        if (features["trends"]["heart_rate"] == "increasing" and
            features["trends"]["systolic_bp"] == "decreasing"):
            flags.append("hemodynamic_deterioration")

        if (features["trends"]["temperature"] == "increasing" and
            features["trends"]["heart_rate"] == "increasing"):
            flags.append("possible_sepsis_pattern")

    return flags

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
