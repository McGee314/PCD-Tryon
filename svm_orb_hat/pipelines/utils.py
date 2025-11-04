"""
Utility functions for the SVM+ORB face detector pipeline.
Includes NMS, IoU computation, timing, logging, visualization, and config management.
"""

import json
import logging
import time
import random
from functools import wraps
from pathlib import Path
from typing import List, Tuple, Dict, Any

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def setup_logger(name: str = "svm_orb_hat", level: int = logging.INFO) -> logging.Logger:
    """
    Configure and return a logger with colored formatting.
    
    Args:
        name: Logger name
        level: Logging level (default: INFO)
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)


def timing_decorator(func):
    """
    Decorator to measure and log function execution time.
    
    Args:
        func: Function to decorate
        
    Returns:
        Wrapped function with timing
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger = setup_logger()
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        logger.info(f"{func.__name__} completed in {elapsed:.2f}s")
        return result
    return wrapper


def compute_iou(box1: Tuple[int, int, int, int], 
                box2: Tuple[int, int, int, int]) -> float:
    """
    Compute Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        box1: (x, y, w, h) format
        box2: (x, y, w, h) format
        
    Returns:
        IoU value between 0 and 1
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Convert to (x1, y1, x2, y2) format
    box1_x2 = x1 + w1
    box1_y2 = y1 + h1
    box2_x2 = x2 + w2
    box2_y2 = y2 + h2
    
    # Compute intersection
    inter_x1 = max(x1, x2)
    inter_y1 = max(y1, y2)
    inter_x2 = min(box1_x2, box2_x2)
    inter_y2 = min(box1_y2, box2_y2)
    
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    
    # Compute union
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def non_max_suppression(boxes: List[Tuple[int, int, int, int]], 
                        scores: List[float], 
                        iou_threshold: float = 0.3) -> List[int]:
    """
    Apply Non-Maximum Suppression to remove overlapping boxes.
    
    Args:
        boxes: List of bounding boxes in (x, y, w, h) format
        scores: Confidence scores for each box
        iou_threshold: IoU threshold for suppression (default: 0.3)
        
    Returns:
        List of indices to keep after NMS
    """
    if len(boxes) == 0:
        return []
    
    # Sort by scores in descending order
    indices = np.argsort(scores)[::-1].tolist()
    keep = []
    
    while len(indices) > 0:
        # Keep the box with highest score
        current = indices[0]
        keep.append(current)
        indices.pop(0)
        
        # Remove boxes with high IoU overlap
        remaining = []
        for idx in indices:
            iou = compute_iou(boxes[current], boxes[idx])
            if iou < iou_threshold:
                remaining.append(idx)
        
        indices = remaining
    
    return keep


def save_config(config: Dict[str, Any], path: Path) -> None:
    """
    Save configuration dictionary to JSON file.
    
    Args:
        config: Configuration dictionary
        path: Output path for JSON file
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)


def load_config(path: Path) -> Dict[str, Any]:
    """
    Load configuration from JSON file.
    
    Args:
        path: Path to JSON configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(path, 'r') as f:
        return json.load(f)


def visualize_keypoints(image: np.ndarray, 
                        keypoints: List[cv2.KeyPoint], 
                        title: str = "ORB Keypoints") -> None:
    """
    Visualize ORB keypoints on an image.
    
    Args:
        image: Input image (grayscale or color)
        keypoints: List of cv2.KeyPoint objects
        title: Plot title
    """
    img_with_kp = cv2.drawKeypoints(
        image, keypoints, None, 
        color=(0, 255, 0), 
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    
    plt.figure(figsize=(12, 8))
    if len(img_with_kp.shape) == 3:
        plt.imshow(cv2.cvtColor(img_with_kp, cv2.COLOR_BGR2RGB))
    else:
        plt.imshow(img_with_kp, cmap='gray')
    plt.title(f"{title} ({len(keypoints)} keypoints)")
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def visualize_bovw_histogram(histogram: np.ndarray, 
                             title: str = "BoVW Histogram") -> None:
    """
    Visualize a Bag of Visual Words histogram.
    
    Args:
        histogram: BoVW feature vector
        title: Plot title
    """
    plt.figure(figsize=(12, 4))
    plt.bar(range(len(histogram)), histogram)
    plt.title(title)
    plt.xlabel("Visual Word Index")
    plt.ylabel("Normalized Frequency")
    plt.tight_layout()
    plt.show()


def visualize_detections(image: np.ndarray, 
                        boxes: List[Tuple[int, int, int, int]], 
                        scores: List[float] = None,
                        title: str = "Face Detections") -> None:
    """
    Visualize face detection bounding boxes on an image.
    
    Args:
        image: Input image (BGR format)
        boxes: List of bounding boxes in (x, y, w, h) format
        scores: Optional confidence scores for each box
        title: Plot title
    """
    fig, ax = plt.subplots(1, figsize=(12, 8))
    
    # Convert BGR to RGB for matplotlib
    if len(image.shape) == 3:
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    ax.imshow(img_rgb)
    
    for i, (x, y, w, h) in enumerate(boxes):
        rect = Rectangle((x, y), w, h, linewidth=2, 
                        edgecolor='green', facecolor='none')
        ax.add_patch(rect)
        
        if scores is not None:
            ax.text(x, y - 5, f"{scores[i]:.2f}", 
                   color='green', fontsize=10, 
                   bbox=dict(facecolor='white', alpha=0.7))
    
    ax.set_title(f"{title} ({len(boxes)} faces)")
    ax.axis('off')
    plt.tight_layout()
    plt.show()


def draw_boxes_on_image(image: np.ndarray, 
                        boxes: List[Tuple[int, int, int, int]], 
                        scores: List[float] = None,
                        color: Tuple[int, int, int] = (0, 255, 0),
                        thickness: int = 2) -> np.ndarray:
    """
    Draw bounding boxes on image (for video/webcam display).
    
    Args:
        image: Input image (BGR format)
        boxes: List of bounding boxes in (x, y, w, h) format
        scores: Optional confidence scores for each box
        color: Box color in BGR format (default: green)
        thickness: Line thickness (default: 2)
        
    Returns:
        Image with drawn boxes
    """
    img_copy = image.copy()
    
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(img_copy, (x, y), (x + w, y + h), color, thickness)
        
        if scores is not None:
            label = f"{scores[i]:.2f}"
            cv2.putText(img_copy, label, (x, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness=1)
    
    return img_copy


def resize_image_aspect_ratio(image: np.ndarray, 
                              max_size: int = 1280) -> Tuple[np.ndarray, float]:
    """
    Resize image while maintaining aspect ratio.
    
    Args:
        image: Input image
        max_size: Maximum dimension size
        
    Returns:
        Tuple of (resized_image, scale_factor)
    """
    h, w = image.shape[:2]
    max_dim = max(h, w)
    
    if max_dim <= max_size:
        return image, 1.0
    
    scale = max_size / max_dim
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def set_random_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value (default: 42)
    """
    np.random.seed(seed)
    # sklearn uses numpy's random state


class FPSCounter:
    """
    Simple FPS counter for real-time video processing.
    """
    def __init__(self, window_size: int = 30):
        """
        Initialize FPS counter.
        
        Args:
            window_size: Number of frames to average over
        """
        self.window_size = window_size
        self.timestamps = []
    
    def update(self) -> float:
        """
        Update FPS counter with current timestamp.
        
        Returns:
            Current FPS value
        """
        current_time = time.time()
        self.timestamps.append(current_time)
        
        # Keep only recent timestamps
        if len(self.timestamps) > self.window_size:
            self.timestamps.pop(0)
        
        if len(self.timestamps) < 2:
            return 0.0
        
        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed == 0:
            return 0.0
        
        return (len(self.timestamps) - 1) / elapsed
