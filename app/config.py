"""
ML Service Configuration
"""

import os
from dataclasses import dataclass


@dataclass
class Settings:
    """Application settings."""
    
    # Paths
    MODEL_PATH: str = os.environ.get('MODEL_PATH', 'models/mobilenetv2_skin_analysis.h5')
    INGREDIENTS_PATH: str = os.environ.get('INGREDIENTS_PATH', 'data/ingredientsList.csv')
    
    # ML Settings
    IMAGE_SIZE: tuple = (224, 224)
    CLASS_NAMES: tuple = ('Acne', 'Oily', 'Normal')
    N_CLUSTERS: int = 10  # 3 Anchor Clusters + 7 Supporting Clusters
    MAX_RECOMMENDATIONS: int = 5
    ANCHOR_INGREDIENTS: dict = None
    
    # Grad-CAM
    GRADCAM_ALPHA: float = 0.4

    def __post_init__(self):
        if self.ANCHOR_INGREDIENTS is None:
            self.ANCHOR_INGREDIENTS = {
            "Acne": ["Salicylic Acid", "Azelaic Acid", "Dioic Acid"],
            "Oily": ["Zinc PCA", "Zinc Gluconate", "Phytic Acid"],
            "Normal": ["Ceramides", "Natural Moisturising Factors", "Vitamin E"]
        }

settings = Settings()
