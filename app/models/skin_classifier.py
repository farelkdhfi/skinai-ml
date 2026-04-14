import os
import logging
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input # WAJIB UNTUK SINERGI TRAIN

from app.config import settings

logger = logging.getLogger(__name__)

# Force eager execution for FastAPI compatibility
tf.config.run_functions_eagerly(True)
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'


class SkinClassifier:
    """MobileNetV2-based skin condition classifier."""
    
    _instance = None
    _model: Optional[Model] = None
    _grad_model: Optional[Model] = None
    _last_conv_layer: Optional[str] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_model()
        return cls._instance
    
    def _load_model(self) -> None:
        """Load MobileNetV2 model and setup Grad-CAM."""
        logger.info("Loading AI model...")
        
        try:

            def fixed_dense(*args, **kwargs):
                if 'quantization_config' in kwargs:
                    del kwargs['quantization_config']
                return tf.keras.layers.Dense(*args, **kwargs)
            
            self._model = load_model(
                settings.MODEL_PATH,
                custom_objects={'Dense': fixed_dense}
            )
            
            logger.info("MobileNetV2 model loaded successfully")
            
            # Auto-detect last conv layer for Grad-CAM
            self._last_conv_layer = self._find_last_conv_layer()
            logger.info(f"Grad-CAM target layer: {self._last_conv_layer}")
            
            # Build Grad-CAM model
            self._grad_model = self._build_grad_model()
            if self._grad_model:
                logger.info("Grad-CAM model ready")
            
        except FileNotFoundError:
            logger.error(f"Model file not found: {settings.MODEL_PATH}")
            self._model = None
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self._model = None
    
    def _find_last_conv_layer(self) -> str:
        """Find the last convolutional layer in the model."""
        if self._model is None:
            return "Conv_1"
        
        for layer in reversed(self._model.layers):
            if 'Conv' in layer.name or 'out_relu' in layer.name:
                return layer.name
        
        return "Conv_1"
    
    def _build_grad_model(self) -> Optional[Model]:
        """Build Grad-CAM model from main model."""
        if self._model is None:
            return None
        
        try:
            model_input = self._model.input
            if isinstance(model_input, list):
                model_input = model_input[0]
            
            return Model(
                inputs=model_input,
                outputs=[
                    self._model.get_layer(self._last_conv_layer).output,
                    self._model.output
                ]
            )
        except Exception as e:
            logger.warning(f"Failed to build Grad-CAM model: {e}")
            return None
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None
    
    def _apply_clahe(self, img: np.ndarray) -> np.ndarray:
        """
        Internal helper: Apply CLAHE sesuai config training.
        """
        import cv2
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)

        # RGB to LAB (Sesuai kode train)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        # Parameter IDENTIK dengan training: clipLimit=2.0, tileGridSize=(8,8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)

        limg = cv2.merge((cl, a, b))
        final = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        return final

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess pipeline: BGR->RGB -> Resize -> CLAHE -> Normalize (MobileNetV2 style)
        """
        import cv2
        
        # 1. BGR (OpenCV) to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 2. Resize ke 224x224 (Sesuai settings.IMAGE_SIZE)
        # Menggunakan INTER_AREA untuk downsampling yang lebih baik sesuai training
        resized = cv2.resize(image_rgb, settings.IMAGE_SIZE, interpolation=cv2.INTER_AREA)

        # 3. Apply CLAHE (Crucial untuk akurasi)
        processed_img = self._apply_clahe(resized)
        
        # 4. NORMALISASI: Menggunakan preprocess_input bawaan MobileNetV2
        # Mengubah range 0-255 menjadi -1 sampai 1 (Sesuai fungsi training)
        img_float = processed_img.astype('float32')
        normalized = preprocess_input(img_float)
        
        # 5. Expand dims (1, 224, 224, 3)
        return np.expand_dims(normalized, axis=0)
    
    def predict(self, image: np.ndarray) -> Tuple[str, float, int]:
        """
        Predict skin condition from preprocessed image.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded")
        
        prediction = self._model.predict(image, verbose=0)
        class_idx = int(np.argmax(prediction[0]))
        confidence = float(np.max(prediction[0]))
        class_name = settings.CLASS_NAMES[class_idx]
        
        return class_name, confidence, class_idx

    def predict_proba(self, image: np.ndarray) -> Dict[str, float]:
        """
        Mendapatkan probabilitas komplit untuk seluruh kelas (dibutuhkan untuk Region-Aware Voting).
        """
        if self._model is None:
            raise RuntimeError("Model not loaded")
            
        prediction = self._model.predict(image, verbose=0)[0]
        
        # Mapping probabilitas ke masing-masing nama kelas dari settings
        probs_dict = {
            settings.CLASS_NAMES[i]: float(prediction[i]) 
            for i in range(len(settings.CLASS_NAMES))
        }
        
        return probs_dict
    
    def generate_gradcam(self, image: np.ndarray, class_idx: int) -> Optional[np.ndarray]:
        """
        Generate Grad-CAM heatmap for given prediction.
        """
        if self._grad_model is None:
            return None
        
        try:
            with tf.GradientTape() as tape:
                outputs = self._grad_model(image)
                conv_outputs = outputs[0]
                predictions = outputs[1]
                
                if isinstance(predictions, list):
                    predictions = predictions[0]
                
                class_channel = predictions[:, class_idx]
            
            grads = tape.gradient(class_channel, conv_outputs)
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_outputs = conv_outputs[0]
            
            heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            
            # Normalisasi heatmap (0-1)
            heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
            
            return heatmap.numpy()
            
        except Exception as e:
            logger.warning(f"Grad-CAM generation failed: {e}")
            return None