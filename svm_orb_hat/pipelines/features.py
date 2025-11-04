"""
Feature extraction module: ORB keypoints, k-means codebook, and Bag of Visual Words encoding.
"""

from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
import joblib
from sklearn.cluster import MiniBatchKMeans

from .utils import setup_logger, timing_decorator


logger = setup_logger(__name__)


class ORBFeatureExtractor:
    """
    Extracts ORB features and encodes them using Bag of Visual Words.
    """
    
    def __init__(self, 
                 n_features: int = 500,
                 scale_factor: float = 1.2,
                 n_levels: int = 8):
        """
        Initialize ORB feature extractor.
        
        Args:
            n_features: Maximum number of ORB keypoints per image (default: 500)
            scale_factor: Pyramid decimation ratio for ORB (default: 1.2)
            n_levels: Number of pyramid levels for ORB (default: 8)
        """
        self.n_features = n_features
        self.orb = cv2.ORB_create(
            nfeatures=n_features,
            scaleFactor=scale_factor,
            nlevels=n_levels
        )
        logger.info(f"Initialized ORB with {n_features} features, "
                   f"scale={scale_factor}, levels={n_levels}")
    
    def extract_descriptors(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract ORB descriptors from a grayscale image.
        
        Args:
            image: Grayscale image
            
        Returns:
            ORB descriptors (N x 32) or None if no keypoints found
        """
        # Ensure grayscale
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect keypoints and compute descriptors
        keypoints, descriptors = self.orb.detectAndCompute(image, None)
        
        if descriptors is None or len(descriptors) == 0:
            return None
        
        return descriptors
    
    @timing_decorator
    def extract_descriptors_batch(self, images: np.ndarray) -> List[Optional[np.ndarray]]:
        """
        Extract ORB descriptors from a batch of images.
        
        Args:
            images: Array of grayscale images (N, H, W)
            
        Returns:
            List of descriptor arrays (one per image, or None if no keypoints)
        """
        descriptors_list = []
        
        for i, img in enumerate(images):
            desc = self.extract_descriptors(img)
            descriptors_list.append(desc)
            
            if (i + 1) % 100 == 0:
                logger.info(f"Extracted descriptors from {i+1}/{len(images)} images")
        
        logger.info(f"Extracted descriptors from {len(images)} images")
        valid_count = sum(1 for d in descriptors_list if d is not None)
        logger.info(f"{valid_count}/{len(images)} images had valid descriptors")
        
        return descriptors_list


class BoVWEncoder:
    """
    Bag of Visual Words encoder using k-means clustering.
    """
    
    def __init__(self, 
                 n_clusters: int = 256,
                 max_iter: int = 100,
                 batch_size: int = 1000,
                 random_state: int = 42):
        """
        Initialize BoVW encoder.
        
        Args:
            n_clusters: Number of visual words (codebook size, default: 256)
            max_iter: Maximum k-means iterations (default: 100)
            batch_size: Mini-batch size for k-means (default: 1000)
            random_state: Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.random_state = random_state
        self.kmeans = None
        
        logger.info(f"Initialized BoVW encoder with k={n_clusters}")
    
    @timing_decorator
    def build_codebook(self, 
                      descriptors_list: List[np.ndarray],
                      max_descriptors: int = 200000) -> 'BoVWEncoder':
        """
        Build visual vocabulary (codebook) using k-means clustering.
        
        Args:
            descriptors_list: List of descriptor arrays from multiple images
            max_descriptors: Maximum descriptors to use for training (default: 200k)
            
        Returns:
            Self (for method chaining)
        """
        # Filter out None values and collect all descriptors
        valid_descriptors = [d for d in descriptors_list if d is not None]
        
        if len(valid_descriptors) == 0:
            raise ValueError("No valid descriptors found to build codebook")
        
        # Stack all descriptors
        all_descriptors = np.vstack(valid_descriptors)
        logger.info(f"Collected {len(all_descriptors)} total descriptors from {len(valid_descriptors)} images")
        
        # Subsample if too many descriptors
        if len(all_descriptors) > max_descriptors:
            logger.info(f"Subsampling {max_descriptors} descriptors from {len(all_descriptors)}")
            indices = np.random.choice(len(all_descriptors), max_descriptors, replace=False)
            all_descriptors = all_descriptors[indices]
        
        # Convert to float32 for k-means
        all_descriptors = all_descriptors.astype(np.float32)
        
        # Train k-means
        logger.info(f"Training k-means with k={self.n_clusters}...")
        self.kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            max_iter=self.max_iter,
            batch_size=self.batch_size,
            random_state=self.random_state,
            verbose=1
        )
        self.kmeans.fit(all_descriptors)
        
        logger.info(f"Codebook built with {self.n_clusters} visual words")
        return self
    
    def encode_descriptors(self, descriptors: Optional[np.ndarray]) -> np.ndarray:
        """
        Encode ORB descriptors into BoVW histogram.
        
        Args:
            descriptors: ORB descriptors (N x 32) or None
            
        Returns:
            L1-normalized histogram of visual words (length = n_clusters)
        """
        if self.kmeans is None:
            raise ValueError("Codebook not built. Call build_codebook() first.")
        
        # Handle empty descriptors (fallback to uniform distribution)
        if descriptors is None or len(descriptors) == 0:
            # Return small uniform histogram as fallback
            histogram = np.ones(self.n_clusters, dtype=np.float32) / self.n_clusters
            return histogram
        
        # Convert to float32
        descriptors = descriptors.astype(np.float32)
        
        # Assign each descriptor to nearest cluster
        labels = self.kmeans.predict(descriptors)
        
        # Build histogram
        histogram = np.bincount(labels, minlength=self.n_clusters).astype(np.float32)
        
        # L1 normalization
        total = histogram.sum()
        if total > 0:
            histogram = histogram / total
        
        return histogram
    
    @timing_decorator
    def encode_batch(self, descriptors_list: List[Optional[np.ndarray]]) -> np.ndarray:
        """
        Encode a batch of descriptor arrays into BoVW histograms.
        
        Args:
            descriptors_list: List of descriptor arrays (one per image)
            
        Returns:
            Array of BoVW histograms (N x n_clusters)
        """
        histograms = []
        
        for i, desc in enumerate(descriptors_list):
            hist = self.encode_descriptors(desc)
            histograms.append(hist)
            
            if (i + 1) % 100 == 0:
                logger.info(f"Encoded {i+1}/{len(descriptors_list)} images")
        
        histograms = np.array(histograms)
        logger.info(f"Encoded {len(histograms)} BoVW histograms")
        
        return histograms
    
    def save(self, path: Path) -> None:
        """
        Save codebook to disk.
        
        Args:
            path: Output path for codebook file
        """
        if self.kmeans is None:
            raise ValueError("No codebook to save. Train codebook first.")
        
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.kmeans, path)
        logger.info(f"Saved codebook to {path}")
    
    def load(self, path: Path) -> 'BoVWEncoder':
        """
        Load codebook from disk.
        
        Args:
            path: Path to codebook file
            
        Returns:
            Self (for method chaining)
        """
        self.kmeans = joblib.load(path)
        self.n_clusters = self.kmeans.n_clusters
        logger.info(f"Loaded codebook from {path} (k={self.n_clusters})")
        return self


class FeaturePipeline:
    """
    Complete feature extraction pipeline: ORB + BoVW.
    """
    
    def __init__(self, 
                 n_features: int = 500,
                 n_clusters: int = 256,
                 max_descriptors: int = 200000):
        """
        Initialize feature pipeline.
        
        Args:
            n_features: Number of ORB keypoints per image
            n_clusters: Number of visual words in codebook
            max_descriptors: Max descriptors for codebook training
        """
        self.orb_extractor = ORBFeatureExtractor(n_features=n_features)
        self.bovw_encoder = BoVWEncoder(n_clusters=n_clusters)
        self.max_descriptors = max_descriptors
        
        logger.info(f"Initialized FeaturePipeline (ORB={n_features}, BoVW k={n_clusters})")
    
    @timing_decorator
    def fit_transform(self, images: np.ndarray) -> np.ndarray:
        """
        Build codebook and extract features from training images.
        
        Args:
            images: Array of grayscale images (N, H, W)
            
        Returns:
            BoVW feature vectors (N x n_clusters)
        """
        # Extract ORB descriptors
        descriptors_list = self.orb_extractor.extract_descriptors_batch(images)
        
        # Build codebook
        self.bovw_encoder.build_codebook(descriptors_list, max_descriptors=self.max_descriptors)
        
        # Encode to BoVW
        features = self.bovw_encoder.encode_batch(descriptors_list)
        
        return features
    
    @timing_decorator
    def transform(self, images: np.ndarray) -> np.ndarray:
        """
        Extract features from images using existing codebook.
        
        Args:
            images: Array of grayscale images (N, H, W)
            
        Returns:
            BoVW feature vectors (N x n_clusters)
        """
        # Extract ORB descriptors
        descriptors_list = self.orb_extractor.extract_descriptors_batch(images)
        
        # Encode to BoVW
        features = self.bovw_encoder.encode_batch(descriptors_list)
        
        return features
    
    def save_codebook(self, path: Path) -> None:
        """
        Save codebook to disk.
        
        Args:
            path: Output path for codebook file
        """
        self.bovw_encoder.save(path)
    
    def load_codebook(self, path: Path) -> None:
        """
        Load codebook from disk.
        
        Args:
            path: Path to codebook file
        """
        self.bovw_encoder.load(path)
