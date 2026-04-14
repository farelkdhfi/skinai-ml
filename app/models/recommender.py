"""
Condition-Anchored Semantic Clustering Recommender System
"""

import os
import ast
import logging
from typing import List, Dict, Any, Optional, Tuple

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans, kmeans_plusplus

from app.config import settings

logger = logging.getLogger(__name__)


class ConditionAnchoredRecommender:
    """Condition-Anchored Recommender: Semantic Clustering dengan inisialisasi Anchor."""
    
    _instance = None
    _df: Optional[pd.DataFrame] = None
    _tfidf: Optional[TfidfVectorizer] = None
    _kmeans: Optional[KMeans] = None
    _is_ready: bool = False
    _condition_clusters: Dict[str, int] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self) -> None:
        """Load ingredients data and train condition-anchored clustering model."""
        logger.info("Initializing Condition-Anchored Recommender...")
        
        try:
            self._df = pd.read_csv(settings.INGREDIENTS_PATH)
            self._df = self._df.dropna(subset=['name', 'what_does_it_do', 'who_is_it_good_for'])
            # Reset index penting untuk sinkronisasi baris DF dengan matrix Sparse TF-IDF
            self._df = self._df.reset_index(drop=True)
            
            self._df['cleaned_target'] = self._df['who_is_it_good_for'].apply(self._clean_target)
            
            # TF-IDF Vectorization
            self._tfidf = TfidfVectorizer(stop_words='english', max_features=500, ngram_range=(1, 2))
            tfidf_matrix = self._tfidf.fit_transform(self._df['who_is_it_good_for'])
            
            # 1. Bangun centroid dari anchor ingredients
            anchor_centroids = self._build_anchor_centroids(tfidf_matrix, self._df)
            
            # 2. Jalankan K-Means dengan inisialisasi centroid campuran
            self._kmeans = self._run_anchored_clustering(tfidf_matrix, anchor_centroids)
            self._df['cluster'] = self._kmeans.labels_
            
            # 3. Identifikasi pemetaan Cluster ID ke Kondisi Kulit
            self._condition_clusters = self._identify_condition_clusters(self._df, settings.ANCHOR_INGREDIENTS)
            
            self._is_ready = True
            logger.info(f"Recommender ready: {len(self._df)} ingredients, {settings.N_CLUSTERS} clusters mapped.")
            
        except FileNotFoundError:
            logger.error(f"Ingredients file not found: {settings.INGREDIENTS_PATH}")
            self._is_ready = False
        except Exception as e:
            logger.error(f"Failed to initialize recommender: {e}")
            self._is_ready = False

    def _build_anchor_centroids(self, tfidf_matrix, df) -> Dict[str, np.ndarray]:
        """Menghitung centroid awal menggunakan rata-rata vektor dari anchor ingredients."""
        centroids = {}
        df_names_lower = df['name'].str.lower()
        
        for cond, anchors in settings.ANCHOR_INGREDIENTS.items():
            valid_anchors = [a for a in anchors if a.lower() in df_names_lower.values]
            
            # Fallback jika anchor ditemukan kurang dari 3
            if len(valid_anchors) < 3:
                logger.warning(f"Kurang dari 3 anchor ditemukan untuk {cond}. Fallback ke K-Means++.")
                fallback_centroid, _ = kmeans_plusplus(tfidf_matrix, n_clusters=1, random_state=42)
                centroids[cond] = fallback_centroid.flatten()
            else:
                anchor_indices = df[df_names_lower.isin([a.lower() for a in valid_anchors])].index
                centroid = np.asarray(tfidf_matrix[anchor_indices].mean(axis=0)).flatten()
                centroids[cond] = centroid
                
        return centroids

    def _run_anchored_clustering(self, tfidf_matrix, anchor_centroids) -> KMeans:
        """Menjalankan K-Means dengan centroid anchor gabungan K-Means++."""
        precomputed = []
        for cond in ["Acne", "Oily", "Normal"]:
            precomputed.append(anchor_centroids[cond])
            
        # Dapatkan supporting centroids untuk mengisi sisa K (K - 3) menggunakan k-means++
        n_supporting = settings.N_CLUSTERS - len(precomputed)
        supporting_centroids, _ = kmeans_plusplus(tfidf_matrix, n_clusters=n_supporting, random_state=42)
        
        # Stack array menjadi satu bentuk array centroid (N_CLUSTERS x n_features)
        all_centroids = np.vstack(precomputed + [supporting_centroids])
        
        # Eksekusi K-Means precomputed, n_init harus 1
        kmeans = KMeans(
            n_clusters=settings.N_CLUSTERS, 
            init=all_centroids, 
            n_init=1, 
            max_iter=300, 
            random_state=42
        )
        kmeans.fit(tfidf_matrix)
        return kmeans

    def _identify_condition_clusters(self, df, anchor_names) -> Dict[str, int]:
        """Mengidentifikasi cluster yang menangani kondisi spesifik (Mayoritas Anchor)."""
        condition_clusters = {}
        df_names_lower = df['name'].str.lower()
        
        for cond, anchors in anchor_names.items():
            valid_anchors = [a for a in anchors if a.lower() in df_names_lower.values]
            if not valid_anchors:
                continue
                
            anchor_indices = df[df_names_lower.isin([a.lower() for a in valid_anchors])].index
            cluster_assignments = df.loc[anchor_indices, 'cluster']
            
            # Mode memberikan mayoritas nilai (paling sering muncul)
            majority_cluster = cluster_assignments.mode()[0]
            condition_clusters[cond] = majority_cluster
            
        return condition_clusters

    @staticmethod
    def _clean_target(text: Any) -> str:
        try:
            if isinstance(text, str) and text.strip().startswith('['):
                items = ast.literal_eval(text)
                return ", ".join([i.strip().lower() for i in items if i.strip()])
            return str(text).lower()
        except (ValueError, SyntaxError):
            return str(text).lower()
    
    @property
    def is_ready(self) -> bool:
        return self._is_ready
    
    def _format_ingredient(self, row: pd.Series) -> Dict[str, Any]:
        return {
            "name": row.get('name', ''),
            "scientific_name": row.get('scientific_name', None),
            "description": row.get('description', None),
            "what_it_does": str(row.get('what_does_it_do', ''))[:200],
            "who_is_it_good_for": str(row.get('who_is_it_good_for', '')),
            "who_should_avoid": row.get('who_should_avoid', None),
            "reference_url": row.get('reference_url', None)
        }
    
    def get_recommendations(self, skin_condition: str) -> Tuple[List[Dict], List[Dict]]:
        if not self._is_ready:
            return [], []
            
        target_cluster = self._condition_clusters.get(skin_condition)
        if target_cluster is None:
            return [], []
            
        # Primary Candidates: Ambil dari cluster yang terkait dengan kondisi tersebut
        primary_df = self._df[self._df['cluster'] == target_cluster]
        primary = []
        
        # Sample untuk mendapat bahan agar random, dibatasi oleh MAX_RECOMMENDATIONS
        for _, row in primary_df.sample(frac=1).head(settings.MAX_RECOMMENDATIONS).iterrows():
            primary.append(self._format_ingredient(row))
            
        # Alternative Candidates: Ambil dari cluster yang bersifat supporting
        anchor_clusters = set(self._condition_clusters.values())
        alternatives_df = self._df[~self._df['cluster'].isin(anchor_clusters)]
        
        # Mencegah redundansi jika nama tidak sengaja overlap
        primary_names = [p['name'] for p in primary]
        alternatives_df = alternatives_df[~alternatives_df['name'].isin(primary_names)]
        
        alternatives = []
        for _, row in alternatives_df.sample(frac=1).head(settings.MAX_RECOMMENDATIONS).iterrows():
            alternatives.append(self._format_ingredient(row))
            
        return primary, alternatives