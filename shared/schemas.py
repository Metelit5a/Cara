from pydantic import BaseModel, Field
from typing import Dict, List, Optional
from datetime import datetime
from enum import Enum


class AcneSeverity(str, Enum):
    CLEAR = "clear"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


class SkinType(str, Enum):
    OILY = "oily"
    DRY = "dry"
    NORMAL = "normal"
    COMBINATION = "combination"


class SkinIssue(str, Enum):
    HEALTHY = "healthy"
    BLACKHEADS = "blackheads"
    DARK_SPOTS = "dark_spots"
    PORES = "pores"
    WRINKLES = "wrinkles"


class SkinCondition(str, Enum):
    PORES = "pores"
    BLACKHEADS = "blackheads"


class PoreSeverity(str, Enum):
    MINIMAL = "minimal"
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


class AnalysisStatus(str, Enum):
    SUCCESS = "success"
    LOW_CONFIDENCE = "low_confidence"
    NO_FACE = "no_face_detected"
    ERROR = "error"


class ModelPrediction(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_name: str
    predicted_class: int
    predicted_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    all_probabilities: List[float]


class SkinConditionFinding(BaseModel):
    label: SkinCondition
    confidence: float = Field(ge=0.0, le=1.0)


class MultiLabelPrediction(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_name: str
    findings: List[SkinConditionFinding] = []
    all_scores: Dict[str, float] = {}


class PreprocessingResult(BaseModel):
    success: bool
    face_detected: bool
    message: str = ""


class Recommendation(BaseModel):
    ingredient: str
    reason: str
    category: str = ""


class BLPResult(BaseModel):
    acne_severity: AcneSeverity
    skin_type: Optional[SkinType] = None
    skin_conditions: List[SkinCondition] = []
    recommendations: List[Recommendation]
    explanation: str
    educational_note: str


class AnalysisReport(BaseModel):
    id: str
    user_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    status: AnalysisStatus
    acne_severity: Optional[AcneSeverity] = None
    skin_type: Optional[SkinType] = None
    skin_conditions: List[SkinConditionFinding] = []
    acne_confidence: Optional[float] = None
    skin_type_confidence: Optional[float] = None
    skin_issue: Optional[SkinIssue] = None
    skin_issue_confidence: Optional[float] = None
    explanation: Optional[str] = None
    recommendations: List[Recommendation] = []
    educational_note: Optional[str] = None
    message: Optional[str] = None


class AnalyzeResponse(BaseModel):
    report: AnalysisReport


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str = "healthy"
    models_loaded: List[str] = []
    version: str = "0.1.0"


class UserCreate(BaseModel):
    username: str
    email: str
    password: str


class UserLogin(BaseModel):
    email: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
