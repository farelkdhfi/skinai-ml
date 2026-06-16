"""
Utility Functions
Image processing, voting logic, and helpers
"""

import base64
import logging
from typing import Dict, List, Optional, Any

import numpy as np
import cv2

from app.config import settings

logger = logging.getLogger(__name__)


def decode_base64_image(b64_string: str) -> np.ndarray:
    """Decode base64 string to OpenCV image."""
    try:
        if ',' in b64_string:
            b64_string = b64_string.split(',')[1]
        
        img_bytes = base64.b64decode(b64_string)
        img_array = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError("Failed to decode image")
        
        return img
    except Exception as e:
        raise ValueError(f"Image decode error: {e}")


def encode_image_to_base64(img: np.ndarray, with_prefix: bool = True) -> str:
    """Encode OpenCV image to base64 string."""
    _, buffer = cv2.imencode('.jpg', img)
    b64_str = base64.b64encode(buffer).decode('utf-8')
    
    if with_prefix:
        return f"data:image/jpeg;base64,{b64_str}"
    return b64_str


def create_heatmap_overlay(original_img: np.ndarray, heatmap: np.ndarray, alpha: float = None) -> Optional[np.ndarray]:
    """Create heatmap overlay on original image."""
    if heatmap is None:
        return None
    
    if alpha is None:
        alpha = settings.GRADCAM_ALPHA
    
    try:
        heatmap_uint8 = np.uint8(255 * heatmap)
        heatmap_resized = cv2.resize(heatmap_uint8, (original_img.shape[1], original_img.shape[0]))
        heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        
        overlay = cv2.addWeighted(original_img, 1 - alpha, heatmap_colored, alpha, 0)
        return overlay
    except Exception as e:
        logger.warning(f"Heatmap overlay creation failed: {e}")
        return None


def region_aware_voting(
    predictions: List[Dict[str, Any]], 
    weights_array: np.ndarray, 
    class_names: List[str], 
    regions: List[str]
) -> Dict[str, Any]:
    
    if not predictions:
        return {"class": "Unknown", "confidence": 0.0, "voting_method": "no_data"}

    if len(predictions) == 1 and predictions[0].get("region") == "single_patch":
        p = predictions[0]
        # Hitung margin simpel (selisih probabilitas tertinggi dan kedua)
        probs_sorted = sorted(p.get("probs_dict", {}).values(), reverse=True)
        margin = (probs_sorted[0] - probs_sorted[1]) if len(probs_sorted) > 1 else 0.0
        
        return {
            "class": p["predicted_class"],
            "predicted_class": p["predicted_class"],
            "confidence": p["confidence"],
            "voting_method": "single_patch_direct",
            "final_weighted_probs": p.get("probs_dict", {}),
            "is_tiebreaker_used": False,
            "margin": round(margin, 4)
        }

    final_probs = {cls: 0.0 for cls in class_names}
    hidung_probs = {}
    
    valid_patches = 0 # Deteksi kalau ada gambar yang ke-skip

    frontend_to_backend_map = {
        "forehead": "dahi",
        "rightcheek": "pipi_kanan",
        "leftcheek": "pipi_kiri",
        "nose": "hidung"
    }

    for p in predictions:
        # PERBAIKAN: Paksa nama region jadi huruf kecil & ganti spasi jadi underscore
        raw_region = p.get("region", "")
        
        # Ubah jadi huruf kecil semua dulu (contoh: "rightCheek" jadi "rightcheek")
        normalized_raw = str(raw_region).lower().replace(" ", "")
        
        # Translate pakai kamus di atas. Kalau nggak ketemu, biarin aja
        r_name = frontend_to_backend_map.get(normalized_raw, normalized_raw)
        
        probs = p.get("probs_dict", {})
        
        if r_name == "hidung":
            hidung_probs = probs
            
        try:
            r_idx = regions.index(r_name)
        except ValueError:
            logger.error(f"❌ BUG DETECTED: Region '{raw_region}' (diterjemahkan jadi '{r_name}') tidak ada di {regions}")
            continue 
            
        valid_patches += 1
            
        for c_idx, c_name in enumerate(class_names):
            w = weights_array[r_idx, c_idx]
            final_probs[c_name] += w * probs.get(c_name, 0.0)

    # PERBAIKAN: Cegah auto-pilih "Acne" kalau semua gambar ke-skip
    if valid_patches == 0:
        return {
            "class": "Error_Region_Mismatch",
            "predicted_class": "Error_Region_Mismatch",
            "confidence": 0.0,
            "voting_method": "error",
            "final_weighted_probs": final_probs,
            "is_tiebreaker_used": False,
            "margin": 0.0
        }

    # Lanjut cari pemenang seperti biasa
    sorted_probs = sorted(final_probs.items(), key=lambda x: x[1], reverse=True)
    top_1_class, top_1_prob = sorted_probs[0]
    top_2_class, top_2_prob = sorted_probs[1]
    
    margin = top_1_prob - top_2_prob
    is_tie = margin < 0.05
    
    if is_tie and hidung_probs:
        final_winner = max(hidung_probs, key=hidung_probs.get)
        tie_status = True
        final_confidence = hidung_probs.get(final_winner, 0.0)
        voting_method = "region_aware_tiebreaker_hidung"
    else:
        final_winner = top_1_class
        tie_status = False
        final_confidence = top_1_prob
        voting_method = "region_aware_weighted"

    return {
        "class": final_winner,
        "predicted_class": final_winner,
        "confidence": round(final_confidence, 4),
        "voting_method": voting_method,
        "final_weighted_probs": {k: round(v, 4) for k, v in final_probs.items()},
        "is_tiebreaker_used": tie_status,
        "margin": round(margin, 4)
    }


def condition_aware_asymmetric_aggregation(
    predictions: List[Dict[str, Any]],
    class_names: List[str],
    acne_max_threshold: float = 0.78,
    acne_min_regions: int = 2,
    acne_single_strong_threshold: float = 0.91,
    normal_guard_for_acne: float = 0.38,
    oily_region_threshold: float = 0.34,
    oily_min_regions: int = 2,
    oily_count_avg_min: float = 0.25,
    oily_avg_threshold: float = 0.30,
    oily_max_trigger: float = 0.52,
    oily_margin_tolerance: float = -0.10,
    normal_min_threshold: float = 0.62,
    normal_fallback_margin: float = 0.14,
) -> Dict[str, Any]:
    """
    CAAA v4 (Best: 0.7905 accuracy)
    Confusion Matrix terbaik:
    Acne  [ 96  10  16 ]
    Oily  [  6  69  26 ]
    Normal[  9  12 133 ]

    Urutan prioritas:
    1. Acne kuat   : 2+ region MAX >= 0.78
    2. Acne tajam  : MAX >= 0.91 AND avg_normal < 0.38
    3a. Oily count : 2+ region masing-masing >= 0.34 AND avg_oily >= 0.25
    3b. Oily signal: avg >= 0.30 OR max >= 0.52, margin > -0.10
    4. Normal ketat: SEMUA region >= 0.62
    5. Fallback    : Normal butuh unggul 0.14 atas Oily
    """
    if not predictions:
        return {
            "class": "Unknown", "predicted_class": "Unknown",
            "confidence": 0.0, "voting_method": "no_data",
            "final_weighted_probs": {}, "is_tiebreaker_used": False, "margin": 0.0
        }

    def _match(name: str, target: str) -> bool:
        return name.strip().lower() == target.lower()

    acne_confidences, oily_confidences, normal_confidences = [], [], []
    for p in predictions:
        for cls, prob in p.get("probs_dict", {}).items():
            if   _match(cls, "Acne"):   acne_confidences.append(prob)
            elif _match(cls, "Oily"):   oily_confidences.append(prob)
            elif _match(cls, "Normal"): normal_confidences.append(prob)

    max_acne_conf = max(acne_confidences)   if acne_confidences   else 0.0
    max_oily_conf = max(oily_confidences)   if oily_confidences   else 0.0
    avg_oily      = sum(oily_confidences)   / len(oily_confidences)   if oily_confidences   else 0.0
    avg_normal    = sum(normal_confidences) / len(normal_confidences) if normal_confidences else 0.0
    avg_acne      = sum(acne_confidences)   / len(acne_confidences)   if acne_confidences   else 0.0

    def _build_result(winner, conf, method, is_tie=False):
        scores = {"Acne": avg_acne, "Oily": avg_oily, "Normal": avg_normal}
        vals = sorted(scores.values(), reverse=True)
        return {
            "class": winner, "predicted_class": winner,
            "confidence": round(conf, 4),
            "voting_method": method,
            "final_weighted_probs": {k: round(v, 4) for k, v in scores.items()},
            "is_tiebreaker_used": is_tie,
            "margin": round(vals[0] - vals[1], 4) if len(vals) > 1 else 0.0
        }

    # ── Aturan 1: Acne kuat — 2+ region setuju ───────────────────────
    acne_trigger_regions = [
        p.get("region", "?") for p in predictions
        if any(_match(cls, "Acne") and prob >= acne_max_threshold
               for cls, prob in p.get("probs_dict", {}).items())
    ]
    if max_acne_conf >= acne_max_threshold and len(acne_trigger_regions) >= acne_min_regions:
        return _build_result("Acne", max_acne_conf, "caaa_acne_multi_region")

    # ── Aturan 2: Acne tajam — 1 region dominan, jelas bukan Normal ──
    if max_acne_conf >= acne_single_strong_threshold and avg_normal < normal_guard_for_acne:
        return _build_result("Acne", max_acne_conf, "caaa_acne_single_strong")

    # ── Aturan 3a: Oily count-based — N region masing-masing setuju ──
    oily_agreeing_regions = sum(
        1 for p in predictions
        if any(_match(cls, "Oily") and prob >= oily_region_threshold
               for cls, prob in p.get("probs_dict", {}).items())
    )
    if oily_agreeing_regions >= oily_min_regions and avg_oily >= oily_count_avg_min:
        return _build_result("Oily", avg_oily, "caaa_oily_count_based")

    # ── Aturan 3b: Oily signal-based — avg atau max tinggi ───────────
    oily_signal   = avg_oily >= oily_avg_threshold or max_oily_conf >= oily_max_trigger
    oily_not_lose = (avg_oily - avg_normal) > oily_margin_tolerance
    if oily_signal and oily_not_lose:
        return _build_result("Oily", avg_oily, "caaa_oily_signal")

    # ── Aturan 4: Normal — semua region harus confident ──────────────
    if normal_confidences and all(c >= normal_min_threshold for c in normal_confidences):
        return _build_result("Normal", avg_normal, "caaa_normal_unanimous")

    # ── Aturan 5: Fallback — Normal butuh margin cukup atas Oily ─────
    scores = {"Acne": avg_acne, "Oily": avg_oily, "Normal": avg_normal}
    winner, winner_conf = max(scores.items(), key=lambda x: x[1])

    if winner == "Normal" and (winner_conf - avg_oily) < normal_fallback_margin:
        return _build_result("Oily", avg_oily, "caaa_fallback_oily_tiebreaker", is_tie=True)

    return _build_result(winner, winner_conf, "caaa_fallback_weighted_avg")


def create_composite_heatmap(full_face_img: np.ndarray, raw_heatmaps: Dict[str, np.ndarray], bboxes: Dict[str, dict], alpha: float = 0.4) -> Optional[np.ndarray]:
    """
    Membuat Composite Facial Condition Map (CFCM) dari multiple raw heatmaps.
    """
    try:
        # 1. Buat kanvas kosong (float32) dengan dimensi sama seperti gambar full-face
        h, w = full_face_img.shape[:2]
        canvas = np.zeros((h, w), dtype=np.float32)

        # 2. Resize dan tiban heatmap ke kanvas
        for region, heatmap in raw_heatmaps.items():
            if heatmap is None or region not in bboxes: 
                continue
            
            box = bboxes[region]
            bx, by, bw, bh = box['x'], box['y'], box['w'], box['h']
            
            # Upsampling heatmap (224x224) ke ukuran bounding box asli dengan interpolasi bilinear
            resized_hm = cv2.resize(heatmap, (bw, bh), interpolation=cv2.INTER_LINEAR)
            
            # Hitung batas koordinat agar tidak out-of-bounds dari kanvas
            y1, y2 = max(0, by), min(h, by + bh)
            x1, x2 = max(0, bx), min(w, bx + bw)
            
            # Hitung batas crop untuk heatmap (jika bounding box melebihi layar)
            hm_y1, hm_y2 = 0, y2 - y1
            hm_x1, hm_x2 = 0, x2 - x1
            
            # Tiban ke kanvas (gunakan np.maximum jika ada ROI yang sedikit tumpang tindih)
            canvas[y1:y2, x1:x2] = np.maximum(canvas[y1:y2, x1:x2], resized_hm[hm_y1:hm_y2, hm_x1:hm_x2])

        # 3. Gaussian Blending pada tepi ROI untuk gradasi natural (sigma=5)
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=5, sigmaY=5)

        # 4. Normalisasi Global & Overlay
        mask = canvas > 0 # Tandai mana area yang ada heatmap-nya (ROI)

        # Normalisasi seluruh kanvas ke range 0-255
        canvas_norm = np.zeros_like(canvas)
        if np.max(canvas) > 0:
            canvas_norm = (canvas / np.max(canvas)) * 255
        canvas_uint8 = np.uint8(canvas_norm)

        # Warnai seluruh kanvas dengan colormap Jet
        colored_canvas = cv2.applyColorMap(canvas_uint8, cv2.COLORMAP_JET)

        # Lakukan overlay. Gunakan np.where agar blending HANYA berlaku di area mask (ROI).
        overlay = full_face_img.copy()
        for c in range(3): # Looping untuk channel B, G, R
            overlay[:, :, c] = np.where(
                mask,
                (1 - alpha) * full_face_img[:, :, c] + alpha * colored_canvas[:, :, c],
                full_face_img[:, :, c]
            )

        return overlay
    except Exception as e:
        logger.error(f"Pembuatan CFCM gagal: {e}")
        return None