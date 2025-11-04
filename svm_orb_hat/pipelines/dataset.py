"""
Dataset loading, ROI proposal, and train/val/test splitting.
Generates face and non-face samples using Haar Cascade for ROI proposals.
"""

import os
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from .utils import setup_logger, timing_decorator, compute_iou


logger = setup_logger(__name__)


class DatasetLoader:
    """
    Handles dataset loading, face ROI proposal, and dataset splitting.
    """
    
    def __init__(self, 
                 cascade_path: Optional[str] = None,
                 roi_size: Tuple[int, int] = (128, 128),
                 min_face_size: Tuple[int, int] = (30, 30)):
        """
        Initialize dataset loader.
        
        Args:
            cascade_path: Path to Haar Cascade XML file (uses default if None)
            roi_size: Target ROI size for feature extraction (default: 128x128)
            min_face_size: Minimum face size for detection (default: 30x30)
        """
        self.roi_size = roi_size
        self.min_face_size = min_face_size
        
        # Load Haar Cascade for face detection
        if cascade_path is None:
            # Use OpenCV's built-in cascade
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise ValueError(f"Failed to load Haar Cascade from {cascade_path}")
        
        logger.info(f"Loaded Haar Cascade from {cascade_path}")
    
    @timing_decorator
    def propose_face_rois(self, 
                         image: np.ndarray,
                         scale_factor: float = 1.1,
                         min_neighbors: int = 3) -> List[Tuple[int, int, int, int]]:
        """
        Propose face ROIs using Haar Cascade detector.
        
        Args:
            image: Input image (BGR or grayscale)
            scale_factor: Detection scale factor (default: 1.1)
            min_neighbors: Minimum neighbors for detection (default: 3)
            
        Returns:
            List of face bounding boxes in (x, y, w, h) format
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=self.min_face_size
        )
        
        return [tuple(face) for face in faces]
    
    def extract_roi(self, 
                   image: np.ndarray, 
                   box: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Extract and resize ROI from image.
        
        Args:
            image: Input image
            box: Bounding box in (x, y, w, h) format
            
        Returns:
            Resized grayscale ROI
        """
        x, y, w, h = box
        h_img, w_img = image.shape[:2]
        
        # Clamp to image boundaries
        x = max(0, x)
        y = max(0, y)
        w = min(w, w_img - x)
        h = min(h, h_img - y)
        
        # Extract ROI
        roi = image[y:y+h, x:x+w]
        
        # Convert to grayscale if needed
        if len(roi.shape) == 3:
            roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # Resize to standard size
        roi_resized = cv2.resize(roi, self.roi_size, interpolation=cv2.INTER_AREA)
        
        return roi_resized
    
    @timing_decorator
    def load_face_samples(self, face_dir: Path) -> List[np.ndarray]:
        """
        Load positive face samples from directory.
        Assumes images are already cropped faces or will detect faces in full images.
        
        Args:
            face_dir: Directory containing face images
            
        Returns:
            List of grayscale face ROIs
        """
        face_samples = []
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp')
        
        face_files = [f for f in Path(face_dir).rglob('*') 
                      if f.suffix.lower() in supported_formats]
        
        logger.info(f"Loading face samples from {face_dir}...")
        
        for img_path in face_files:
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                # Try to detect face in image
                faces = self.propose_face_rois(img)
                
                if len(faces) > 0:
                    # Use detected face
                    for face_box in faces:
                        roi = self.extract_roi(img, face_box)
                        face_samples.append(roi)
                else:
                    # Treat entire image as face (for pre-cropped datasets)
                    if len(img.shape) == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    roi = cv2.resize(img, self.roi_size, interpolation=cv2.INTER_AREA)
                    face_samples.append(roi)
                    
            except Exception as e:
                logger.warning(f"Failed to load {img_path}: {e}")
        
        logger.info(f"Loaded {len(face_samples)} face samples")
        return face_samples
    
    @timing_decorator
    def load_non_face_samples(self, non_face_dir: Path) -> List[np.ndarray]:
        """
        Load negative non-face samples from directory.
        
        Args:
            non_face_dir: Directory containing non-face images
            
        Returns:
            List of grayscale non-face ROIs
        """
        non_face_samples = []
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp')
        
        non_face_files = [f for f in Path(non_face_dir).rglob('*') 
                         if f.suffix.lower() in supported_formats]
        
        logger.info(f"Loading non-face samples from {non_face_dir}...")
        
        for img_path in non_face_files:
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                if len(img.shape) == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                roi = cv2.resize(img, self.roi_size, interpolation=cv2.INTER_AREA)
                non_face_samples.append(roi)
                    
            except Exception as e:
                logger.warning(f"Failed to load {img_path}: {e}")
        
        logger.info(f"Loaded {len(non_face_samples)} non-face samples")
        return non_face_samples
    
    @timing_decorator
    def generate_negative_samples_from_images(self, 
                                              image_dir: Path,
                                              num_samples: int = 500,
                                              iou_threshold: float = 0.3) -> List[np.ndarray]:
        """
        Generate negative samples from full images by extracting random patches
        that don't overlap with detected faces (low IoU).
        
        Args:
            image_dir: Directory containing full images
            num_samples: Target number of negative samples
            iou_threshold: Max IoU with detected faces to consider as negative
            
        Returns:
            List of negative sample ROIs
        """
        negative_samples = []
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp')
        
        image_files = [f for f in Path(image_dir).rglob('*') 
                      if f.suffix.lower() in supported_formats]
        
        logger.info(f"Generating {num_samples} negative samples from {image_dir}...")
        
        max_attempts_per_image = 20
        
        for img_path in image_files:
            if len(negative_samples) >= num_samples:
                break
                
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                h, w = img.shape[:2]
                if h < self.roi_size[1] or w < self.roi_size[0]:
                    continue
                
                # Detect faces
                faces = self.propose_face_rois(img)
                
                # Generate random patches
                for _ in range(max_attempts_per_image):
                    if len(negative_samples) >= num_samples:
                        break
                    
                    # Random patch size (around face size range)
                    patch_w = np.random.randint(60, min(200, w))
                    patch_h = np.random.randint(60, min(200, h))
                    
                    # Random position
                    x = np.random.randint(0, w - patch_w)
                    y = np.random.randint(0, h - patch_h)
                    
                    patch_box = (x, y, patch_w, patch_h)
                    
                    # Check IoU with all detected faces
                    is_negative = True
                    for face_box in faces:
                        iou = compute_iou(patch_box, face_box)
                        if iou > iou_threshold:
                            is_negative = False
                            break
                    
                    if is_negative:
                        roi = self.extract_roi(img, patch_box)
                        negative_samples.append(roi)
                        
            except Exception as e:
                logger.warning(f"Failed to process {img_path}: {e}")
        
        logger.info(f"Generated {len(negative_samples)} negative samples")
        return negative_samples
    
    def split_dataset(self, 
                     X: np.ndarray, 
                     y: np.ndarray,
                     train_ratio: float = 0.7,
                     val_ratio: float = 0.15,
                     test_ratio: float = 0.15,
                     random_state: int = 42) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Split dataset into train/val/test with stratification.
        
        Args:
            X: Feature array (N samples)
            y: Label array (N samples)
            train_ratio: Training set ratio (default: 0.7)
            val_ratio: Validation set ratio (default: 0.15)
            test_ratio: Test set ratio (default: 0.15)
            random_state: Random seed for reproducibility
            
        Returns:
            Dictionary with 'train', 'val', 'test' splits, each containing (X, y)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        # First split: train vs (val + test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, 
            train_size=train_ratio,
            stratify=y,
            random_state=random_state
        )
        
        # Second split: val vs test
        val_size = val_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            train_size=val_size,
            stratify=y_temp,
            random_state=random_state
        )
        
        logger.info(f"Dataset split: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")
        logger.info(f"Class distribution - train: {np.bincount(y_train)}, "
                   f"val: {np.bincount(y_val)}, test: {np.bincount(y_test)}")
        
        return {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }


def prepare_dataset(pos_dir: Path, 
                   neg_dir: Path,
                   roi_size: Tuple[int, int] = (128, 128),
                   cascade_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare complete dataset from face and non-face directories.
    
    Args:
        pos_dir: Directory with positive face samples
        neg_dir: Directory with negative non-face samples
        roi_size: ROI size for feature extraction
        cascade_path: Optional path to custom Haar Cascade
        
    Returns:
        Tuple of (X, y) where X is ROI images, y is labels (1=face, 0=non-face)
    """
    loader = DatasetLoader(cascade_path=cascade_path, roi_size=roi_size)
    
    # Load positive samples
    face_samples = loader.load_face_samples(pos_dir)
    
    # Load negative samples
    non_face_samples = loader.load_non_face_samples(neg_dir)
    
    # Generate additional negatives if needed
    if len(non_face_samples) < len(face_samples):
        logger.info("Generating additional negative samples from face images...")
        additional_negs = loader.generate_negative_samples_from_images(
            pos_dir, 
            num_samples=len(face_samples) - len(non_face_samples)
        )
        non_face_samples.extend(additional_negs)
    
    # Combine into arrays
    X_pos = np.array(face_samples)
    X_neg = np.array(non_face_samples)
    
    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))]).astype(int)
    
    logger.info(f"Final dataset: {len(X)} samples ({len(X_pos)} faces, {len(X_neg)} non-faces)")
    
    return X, y


# ============================================================
# Standalone Functions for CLI Compatibility
# ============================================================

def load_images_from_dir(directory: str) -> List[np.ndarray]:
    """
    Load all images from a directory.
    
    Args:
        directory: Path to image directory
        
    Returns:
        List of loaded images (BGR format)
    """
    images = []
    dir_path = Path(directory)
    
    if not dir_path.exists():
        logger.error(f"Directory not found: {directory}")
        return images
    
    extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    image_files = [f for f in dir_path.rglob('*') if f.suffix.lower() in extensions]
    
    logger.info(f"Found {len(image_files)} images in {directory}")
    
    for img_path in image_files:
        try:
            img = cv2.imread(str(img_path))
            if img is not None:
                images.append(img)
        except Exception as e:
            logger.warning(f"Failed to load {img_path}: {e}")
    
    logger.info(f"Successfully loaded {len(images)} images")
    return images


def propose_face_rois(images: List[np.ndarray], 
                     scale_factor: float = 1.1,
                     min_neighbors: int = 3) -> List[np.ndarray]:
    """
    Propose face ROIs from list of images.
    
    Args:
        images: List of input images
        scale_factor: Haar Cascade scale factor
        min_neighbors: Haar Cascade min neighbors
        
    Returns:
        List of face ROIs (128x128 grayscale)
    """
    loader = DatasetLoader()
    rois = []
    
    for img in images:
        boxes = loader.propose_face_rois(img, scale_factor, min_neighbors)
        for box in boxes:
            roi = loader.extract_roi(img, box)
            rois.append(roi)
    
    logger.info(f"Extracted {len(rois)} face ROIs from {len(images)} images")
    return rois


def generate_negative_samples(images: List[np.ndarray],
                             num_samples: int = 1000) -> List[np.ndarray]:
    """
    Generate negative samples using sliding window.
    
    Args:
        images: List of non-face images
        num_samples: Number of negative samples to generate
        
    Returns:
        List of negative ROIs (128x128 grayscale)
    """
    loader = DatasetLoader()
    rois = []
    samples_per_image = max(1, num_samples // len(images))
    
    for img in images:
        img_rois = loader.generate_negative_samples(img, samples_per_image)
        rois.extend(img_rois)
        if len(rois) >= num_samples:
            break
    
    logger.info(f"Generated {len(rois)} negative ROIs")
    return rois[:num_samples]


def split_dataset(pos_rois: List[np.ndarray],
                 neg_rois: List[np.ndarray],
                 test_size: float = 0.15,
                 val_size: float = 0.15,
                 random_state: int = 42,
                 output_path: Optional[Path] = None) -> Dict:
    """
    Split dataset into train/val/test sets.
    
    Args:
        pos_rois: Positive (face) ROIs
        neg_rois: Negative (non-face) ROIs
        test_size: Test set fraction
        val_size: Validation set fraction
        random_state: Random seed
        output_path: Path to save split indices
        
    Returns:
        Dictionary with 'train', 'val', 'test' splits
    """
    # Combine and create labels
    X = pos_rois + neg_rois
    y = [1] * len(pos_rois) + [0] * len(neg_rois)
    
    # Split train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Split train vs val
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=random_state, stratify=y_temp
    )
    
    splits = {
        'train': {'rois': X_train, 'labels': y_train},
        'val': {'rois': X_val, 'labels': y_val},
        'test': {'rois': X_test, 'labels': y_test}
    }
    
    logger.info(f"Dataset split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    
    # Save split info if path provided
    if output_path:
        split_info = {
            'train_size': len(X_train),
            'val_size': len(X_val),
            'test_size': len(X_test),
            'test_fraction': test_size,
            'val_fraction': val_size,
            'random_state': random_state
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        import json
        with open(output_path, 'w') as f:
            json.dump(split_info, f, indent=2)
        logger.info(f"Split info saved to {output_path}")
    
    return splits


def load_splits(split_path: Path) -> Dict:
    """
    Load saved split information.
    
    Args:
        split_path: Path to split JSON file
        
    Returns:
        Split information dictionary
    """
    import json
    with open(split_path, 'r') as f:
        return json.load(f)
