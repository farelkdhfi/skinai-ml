"""
Pydantic Schemas
Request/Response models for API endpoints
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from uuid import UUID


# =============================================================================
# PREDICTION SCHEMAS
# =============================================================================

class PatchResult(BaseModel):
    """Single patch prediction result."""
    region: str
    predicted_class: str
    confidence: float


class PredictionRequest(BaseModel):
    """Request body for /predict endpoint."""
    images: Dict[str, str] = Field(..., description="Dict of region -> base64 image")


class PredictionResponse(BaseModel):
    """Response for /predict endpoint."""
    status: str
    predictions: List[PatchResult]
    final_result: dict = Field(..., description="{class, confidence, voting_method}")


class PredictionWithGradCAMResponse(BaseModel):
    """Response for /predict-with-gradcam endpoint."""
    status: str
    predictions: List[PatchResult]
    final_result: dict
    gradcam_heatmaps: Dict[str, Optional[str]] = Field(..., description="region -> base64 heatmap")


# =============================================================================
# RECOMMENDATION SCHEMAS
# =============================================================================

class Ingredient(BaseModel):
    """Single ingredient recommendation."""
    name: str
    scientific_name: Optional[str] = None
    description: Optional[str] = None
    what_it_does: str
    who_is_it_good_for: str
    who_should_avoid: Optional[str] = None
    reference_url: Optional[str] = None


class RecommendationRequest(BaseModel):
    """Request body for /recommend endpoint."""
    skin_condition: str = Field(..., pattern="^(Acne|Oily|Normal)$")


class RecommendationResponse(BaseModel):
    """Response for /recommend endpoint."""
    status: str
    skin_condition: str
    primary_ingredients: List[Ingredient] = Field(..., description="Rule-based recommendations")
    alternative_ingredients: List[Ingredient] = Field(..., description="Clustering-based recommendations")


# =============================================================================
# HISTORY SCHEMAS
# =============================================================================

class AnalysisPatch(BaseModel):
    """Patch data for history storage."""
    region: str
    predicted_class: str
    confidence: float


class AnalysisCreate(BaseModel):
    """Request body for POST /history."""
    skin_condition: str
    confidence_score: float
    patches_analyzed: int
    voting_method: str
    patches: List[AnalysisPatch]


class AnalysisResponse(BaseModel):
    """Single analysis record."""
    id: UUID
    created_at: datetime
    skin_condition: str
    confidence_score: float
    patches_analyzed: int
    voting_method: str
    patches: Optional[List[AnalysisPatch]] = None


class HistoryResponse(BaseModel):
    """Response for GET /history."""
    status: str
    total: int
    analyses: List[AnalysisResponse]


# =============================================================================
# DASHBOARD SCHEMAS
# =============================================================================

class DashboardStats(BaseModel):
    """Dashboard statistics."""
    total_analyses: int
    most_frequent_condition: Optional[str]
    average_confidence: float
    improvement_percentage: Optional[float]


class TrendDataPoint(BaseModel):
    """Single data point for trend chart."""
    date: datetime
    condition: str
    confidence: float


class DashboardResponse(BaseModel):
    """Response for GET /dashboard."""
    status: str
    stats: DashboardStats
    trend_data: List[TrendDataPoint]
    recent_analyses: List[AnalysisResponse]


# =============================================================================
# AUTH SCHEMAS
# =============================================================================

class UserCreate(BaseModel):
    """User registration request."""
    email: str
    password: str


class UserLogin(BaseModel):
    """User login request."""
    email: str
    password: str


class TokenResponse(BaseModel):
    """JWT token response."""
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class UserResponse(BaseModel):
    """User info response."""
    id: UUID
    email: str
    created_at: datetime


# =============================================================================
# COMMON SCHEMAS
# =============================================================================

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    database_connected: bool
    version: str


class ErrorResponse(BaseModel):
    """Error response."""
    status: str = "error"
    message: str
    detail: Optional[Any] = None
