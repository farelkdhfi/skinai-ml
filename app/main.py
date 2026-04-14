"""
ML Service - FastAPI Application
Serves MobileNetV2 predictions, Grad-CAM, and recommendations
"""

import logging
import numpy as np
from contextlib import asynccontextmanager
from typing import Dict, Any, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# REQUEST/RESPONSE MODELS
# =============================================================================

class BoundingBox(BaseModel):
    x: int
    y: int
    w: int
    h: int

class PredictRequest(BaseModel):
    images: Dict[str, str] = Field(..., description="region -> base64 image")
    full_face_image: str | None = Field(None, description="Base64 gambar wajah penuh asli")
    bounding_boxes: Dict[str, BoundingBox] | None = Field(None, description="Koordinat kotak tiap region")

class PredictResponse(BaseModel):
    status: str
    predictions: list
    region_aware_result: dict
    final_result: dict

class PredictWithGradCAMResponse(BaseModel):
    status: str
    predictions: list
    region_aware_result: dict
    final_result: dict
    gradcam_heatmaps: Dict[str, str | None]
    cfcm_image: str | None = Field(None, description="Base64 hasil Composite Facial Condition Map")

class RecommendRequest(BaseModel):
    skin_condition: str = Field(..., pattern="^(Acne|Oily|Normal)$")

class RecommendResponse(BaseModel):
    status: str
    skin_condition: str
    primary_ingredients: list
    alternative_ingredients: list

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    recommender_ready: bool
    version: str


# =============================================================================
# LIFESPAN - LOAD MODELS ON STARTUP
# =============================================================================

classifier = None
recommender = None
region_weights = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier, recommender, region_weights
    
    logger.info("Starting ML Service...")
    
    try:
        from app.models.skin_classifier import SkinClassifier
        from app.models.recommender import ConditionAnchoredRecommender
        
        classifier = SkinClassifier()
        recommender = ConditionAnchoredRecommender()
        
        # Load bobot empiris
        try:
            region_weights = np.load("region_weights.npy")
            logger.info("Region weights loaded successfully from region_weights.npy")
        except FileNotFoundError:
            logger.warning("region_weights.npy not found! Fallback to equal weights.")
            region_weights = np.full((4, 3), 0.25)
            
        logger.info("ML models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
    
    yield
    
    logger.info("ML Service shutting down...")


# =============================================================================
# FASTAPI APP & ROUTES
# =============================================================================

app = FastAPI(
    title="SkinAI ML Service",
    description="Machine Learning service for skin condition classification",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4000", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return {
        "status": "ok",
        "model_loaded": classifier is not None and classifier.is_loaded,
        "recommender_ready": recommender is not None and recommender.is_ready,
        "version": "1.0.0"
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    if classifier is None or not classifier.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        from app.utils.helpers import decode_base64_image, region_aware_voting
        
        predictions = []
        class_names = ["Acne", "Oily", "Normal"]
        regions_list = ["dahi", "pipi_kanan", "pipi_kiri", "hidung"]
        
        for region, b64_image in request.images.items():
            image = decode_base64_image(b64_image)
            preprocessed = classifier.preprocess_image(image)
            
            # Ambil probabilitas komplit
            probs_dict = classifier.predict_proba(preprocessed)
            best_class = max(probs_dict, key=probs_dict.get)
            best_confidence = probs_dict[best_class]
            
            predictions.append({
                "region": region,
                "predicted_class": best_class,
                "confidence": round(float(best_confidence), 4),
                "probs_dict": {k: float(v) for k, v in probs_dict.items()}
            })
            
        # Eksekusi mekanisme voting yang tersisa
        reg_result = region_aware_voting(predictions, region_weights, class_names, regions_list)
        
        return {
            "status": "success",
            "predictions": predictions,
            "region_aware_result": reg_result,
            "final_result": reg_result  # Menggunakan Region-Aware sebagai output ke frontend
        }
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


@app.post("/predict-with-gradcam", response_model=PredictWithGradCAMResponse)
async def predict_with_gradcam(request: PredictRequest):
    if classifier is None or not classifier.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        from app.utils.helpers import (
            decode_base64_image, encode_image_to_base64,
            create_heatmap_overlay, region_aware_voting
        )
        import cv2
        
        predictions = []
        gradcam_heatmaps = {}
        raw_heatmaps_for_cfcm = {}
        class_names = ["Acne", "Oily", "Normal"]
        regions_list = ["dahi", "pipi_kanan", "pipi_kiri", "hidung"]
        
        for region, b64_image in request.images.items():
            image = decode_base64_image(b64_image)
            resized = cv2.resize(image, (224, 224))
            preprocessed = classifier.preprocess_image(image)
            
            probs_dict = classifier.predict_proba(preprocessed)
            class_name = max(probs_dict, key=probs_dict.get)
            confidence = probs_dict[class_name]
            class_idx = class_names.index(class_name) 
            
            predictions.append({
                "region": region,
                "predicted_class": class_name,
                "confidence": round(float(confidence), 4),
                "probs_dict": {k: float(v) for k, v in probs_dict.items()}
            })
            
            heatmap = classifier.generate_gradcam(preprocessed, class_idx)
            raw_heatmaps_for_cfcm[region] = heatmap
            if heatmap is not None:
                overlay = create_heatmap_overlay(resized, heatmap)
                gradcam_heatmaps[region] = encode_image_to_base64(overlay) if overlay is not None else None
            else:
                gradcam_heatmaps[region] = None
        
        # Eksekusi mekanisme voting yang tersisa
        reg_result = region_aware_voting(predictions, region_weights, class_names, regions_list)
        
        cfcm_base64 = None
        if request.full_face_image and request.bounding_boxes:
            from app.utils.helpers import create_composite_heatmap
            
            # Decode gambar wajah penuh
            full_face_img = decode_base64_image(request.full_face_image)
            
            # Konversi objek Pydantic bounding_boxes jadi dictionary Python standar
            bboxes_dict = {k: v.dict() for k, v in request.bounding_boxes.items()}
            
            # Generate gambar CFCM
            cfcm_img = create_composite_heatmap(full_face_img, raw_heatmaps_for_cfcm, bboxes_dict)
            if cfcm_img is not None:
                cfcm_base64 = encode_image_to_base64(cfcm_img)

        return {
            "status": "success",
            "predictions": predictions,
            "region_aware_result": reg_result,
            "final_result": reg_result,
            "gradcam_heatmaps": gradcam_heatmaps,
            "cfcm_image": cfcm_base64
        }
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


@app.post("/recommend", response_model=RecommendResponse)
async def recommend(request: RecommendRequest):
    if recommender is None or not recommender.is_ready:
        raise HTTPException(status_code=503, detail="Recommender not ready")
    
    try:
        primary, alternatives = recommender.get_recommendations(request.skin_condition)
        return {
            "status": "success",
            "skin_condition": request.skin_condition,
            "primary_ingredients": primary,
            "alternative_ingredients": alternatives
        }
    except Exception as e:
        logger.error(f"Recommendation error: {e}")
        raise HTTPException(status_code=500, detail="Recommendation failed")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=5000, reload=True)