"""
Glasses Overlay Module

This module provides functionality to overlay glasses/sunglasses images onto detected faces
with precise eye detection, scaling, positioning, rotation, and alpha blending.

Key Features:
- Glasses PNG loading with alpha channel support
- Precise eye detection using Haar cascade
- Automatic scaling based on eye distance
- Eye-based alignment and rotation
- Configurable vertical positioning
- Alpha blending with boundary clamping
- Support for various glasses styles (regular, sunglasses, etc.)

Author: PCD Tubes ETS Team
"""

import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional, Dict
from pathlib import Path

from pathlib import Path
from typing import Tuple, Optional

import cv2
import numpy as np

from .utils import setup_logger


logger = setup_logger(__name__)


class HatOverlay:
    """
    Handles hat image overlay on detected faces.
    """
    
    def __init__(self, 
                 hat_path: Path,
                 scale_factor: float = 1.2,
                 y_offset_ratio: float = -0.1,
                 enable_rotation: bool = True):
        """
        Initialize hat overlay.
        
        Args:
            hat_path: Path to hat PNG with alpha channel
            scale_factor: Hat width relative to face width (default: 1.2)
            y_offset_ratio: Vertical offset as ratio of face height (default: -0.1, above face)
            enable_rotation: Whether to enable eye-based rotation (default: True)
        """
        self.scale_factor = scale_factor
        self.y_offset_ratio = y_offset_ratio
        self.enable_rotation = enable_rotation
        
        # Load hat image
        self.hat_image = cv2.imread(str(hat_path), cv2.IMREAD_UNCHANGED)
        
        if self.hat_image is None:
            raise ValueError(f"Failed to load hat image from {hat_path}")
        
        # Ensure hat has alpha channel
        if self.hat_image.shape[2] != 4:
            logger.warning(f"Hat image has no alpha channel, adding one")
            # Add opaque alpha channel
            alpha = np.ones((self.hat_image.shape[0], self.hat_image.shape[1], 1), 
                          dtype=self.hat_image.dtype) * 255
            self.hat_image = np.concatenate([self.hat_image, alpha], axis=2)
        
        logger.info(f"Loaded hat image from {hat_path} (size: {self.hat_image.shape[:2]})")
        
        # Load eye cascade for rotation
        if self.enable_rotation:
            try:
                cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
                self.eye_cascade = cv2.CascadeClassifier(cascade_path)
                if self.eye_cascade.empty():
                    logger.warning("Failed to load eye cascade, rotation disabled")
                    self.enable_rotation = False
                else:
                    logger.info("Loaded eye cascade for rotation")
            except Exception as e:
                logger.warning(f"Failed to load eye cascade: {e}, rotation disabled")
                self.enable_rotation = False
    
    def detect_eyes(self, 
                   face_roi: np.ndarray) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """
        Detect eyes in face ROI.
        
        Args:
            face_roi: Face region of interest
            
        Returns:
            Tuple of ((left_eye_x, left_eye_y), (right_eye_x, right_eye_y)) or None
        """
        if not self.enable_rotation or self.eye_cascade is None:
            return None
        
        # Convert to grayscale
        if len(face_roi.shape) == 3:
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_roi
        
        # Detect eyes
        eyes = self.eye_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(20, 20)
        )
        
        if len(eyes) < 2:
            return None
        
        # Sort by x coordinate to get left and right eyes
        eyes = sorted(eyes, key=lambda e: e[0])
        
        # Get centers of two leftmost eyes
        left_eye = eyes[0]
        right_eye = eyes[1]
        
        left_center = (left_eye[0] + left_eye[2] // 2, left_eye[1] + left_eye[3] // 2)
        right_center = (right_eye[0] + right_eye[2] // 2, right_eye[1] + right_eye[3] // 2)
        
        return left_center, right_center
    
    def compute_rotation_angle(self, 
                              left_eye: Tuple[int, int], 
                              right_eye: Tuple[int, int]) -> float:
        """
        Compute rotation angle from eye positions.
        
        Args:
            left_eye: (x, y) coordinates of left eye
            right_eye: (x, y) coordinates of right eye
            
        Returns:
            Rotation angle in degrees
        """
        dx = right_eye[0] - left_eye[0]
        dy = right_eye[1] - left_eye[1]
        
        angle = np.degrees(np.arctan2(dy, dx))
        return angle
    
    def rotate_image(self, 
                    image: np.ndarray, 
                    angle: float) -> np.ndarray:
        """
        Rotate image around its center.
        
        Args:
            image: Input image with alpha channel
            angle: Rotation angle in degrees
            
        Returns:
            Rotated image with alpha channel
        """
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Get rotation matrix
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Compute new bounding box
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        # Adjust translation
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        
        # Rotate with alpha channel handling
        rotated = cv2.warpAffine(image, M, (new_w, new_h), 
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(0, 0, 0, 0))
        
        return rotated
    
    def resize_hat(self, 
                  target_width: int) -> np.ndarray:
        """
        Resize hat to target width while maintaining aspect ratio.
        
        Args:
            target_width: Target width in pixels
            
        Returns:
            Resized hat image with alpha channel
        """
        h, w = self.hat_image.shape[:2]
        aspect_ratio = h / w
        
        target_height = int(target_width * aspect_ratio)
        
        resized = cv2.resize(self.hat_image, (target_width, target_height), 
                           interpolation=cv2.INTER_AREA)
        
        return resized
    
    def alpha_blend(self, 
                   background: np.ndarray, 
                   overlay: np.ndarray, 
                   x: int, 
                   y: int) -> np.ndarray:
        """
        Alpha blend overlay onto background at specified position.
        
        Args:
            background: Background image (BGR)
            overlay: Overlay image with alpha channel (BGRA)
            x: X position (top-left corner)
            y: Y position (top-left corner)
            
        Returns:
            Blended image
        """
        bg_h, bg_w = background.shape[:2]
        ov_h, ov_w = overlay.shape[:2]
        
        # Compute valid region
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(bg_w, x + ov_w)
        y2 = min(bg_h, y + ov_h)
        
        # Check if overlay is completely out of bounds
        if x1 >= x2 or y1 >= y2:
            return background
        
        # Compute overlay region
        ov_x1 = x1 - x
        ov_y1 = y1 - y
        ov_x2 = ov_x1 + (x2 - x1)
        ov_y2 = ov_y1 + (y2 - y1)
        
        # Extract regions
        bg_region = background[y1:y2, x1:x2]
        ov_region = overlay[ov_y1:ov_y2, ov_x1:ov_x2]
        
        # Ensure overlay region is valid
        if ov_region.size == 0 or bg_region.size == 0:
            return background
        
        # Split overlay into color and alpha
        ov_bgr = ov_region[:, :, :3]
        ov_alpha = ov_region[:, :, 3:4] / 255.0
        
        # Alpha blending
        blended_region = (ov_alpha * ov_bgr + (1 - ov_alpha) * bg_region).astype(np.uint8)
        
        # Copy back to background
        result = background.copy()
        result[y1:y2, x1:x2] = blended_region
        
        return result
    
    def apply_hat(self, 
                 image: np.ndarray, 
                 face_box: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Apply hat overlay to a face in the image.
        
        Args:
            image: Input image (BGR)
            face_box: Face bounding box (x, y, w, h)
            
        Returns:
            Image with hat overlay
        """
        x, y, w, h = face_box
        
        # Compute hat size
        hat_width = int(w * self.scale_factor)
        hat_resized = self.resize_hat(hat_width)
        
        # Check for eye-based rotation
        angle = 0.0
        if self.enable_rotation:
            # Extract face ROI
            face_roi = image[y:y+h, x:x+w]
            eyes = self.detect_eyes(face_roi)
            
            if eyes is not None:
                left_eye, right_eye = eyes
                angle = self.compute_rotation_angle(left_eye, right_eye)
                logger.debug(f"Detected eyes, rotation angle: {angle:.1f}°")
                
                # Rotate hat
                if abs(angle) > 2.0:  # Only rotate if significant
                    hat_resized = self.rotate_image(hat_resized, angle)
        
        # Compute position
        hat_h, hat_w = hat_resized.shape[:2]
        hat_x = x + (w - hat_w) // 2
        hat_y = y + int(h * self.y_offset_ratio) - hat_h
        
        # Apply overlay
        result = self.alpha_blend(image, hat_resized, hat_x, hat_y)
        
        return result
    
    def apply_hats(self, 
                  image: np.ndarray, 
                  face_boxes: list) -> np.ndarray:
        """
        Apply hat overlay to multiple faces in the image.
        
        Args:
            image: Input image (BGR)
            face_boxes: List of face bounding boxes (x, y, w, h)
            
        Returns:
            Image with hat overlays on all faces
        """
        result = image.copy()
        
        for face_box in face_boxes:
            try:
                result = self.apply_hat(result, face_box)
            except Exception as e:
                logger.warning(f"Failed to apply hat to face {face_box}: {e}")
        
        return result


def create_sample_hat(output_path: Path, size: Tuple[int, int] = (400, 300)) -> None:
    """
    Create a simple sample hat image for testing.
    
    Args:
        output_path: Path to save the hat image
        size: Hat image size (width, height)
    """
    w, h = size
    
    # Create BGRA image
    hat = np.zeros((h, w, 4), dtype=np.uint8)
    
    # Draw a simple hat shape
    # Top hat style
    
    # Brim
    brim_top = int(h * 0.7)
    brim_bottom = int(h * 0.9)
    cv2.rectangle(hat, (0, brim_top), (w, brim_bottom), (50, 50, 50, 255), -1)
    
    # Crown
    crown_left = int(w * 0.2)
    crown_right = int(w * 0.8)
    crown_bottom = brim_top
    crown_top = int(h * 0.2)
    cv2.rectangle(hat, (crown_left, crown_top), (crown_right, crown_bottom), 
                 (40, 40, 40, 255), -1)
    
    # Add some highlights for 3D effect
    cv2.rectangle(hat, (crown_left, crown_top), (crown_left + 20, crown_bottom), 
                 (80, 80, 80, 255), -1)
    cv2.rectangle(hat, (0, brim_top), (w, brim_top + 10), 
                 (80, 80, 80, 255), -1)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), hat)
    logger.info(f"Created sample hat at {output_path}")
