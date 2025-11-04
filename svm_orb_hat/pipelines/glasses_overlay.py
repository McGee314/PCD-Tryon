"""
Glasses Virtual Try-On Module

This module provides functionality for precise glasses/sunglasses overlay on detected faces
with real-time eye detection, alignment, and natural positioning.

Key Features:
- Eye-based glasses positioning (bridge centered between eyes)
- Automatic scaling based on inter-eye distance
- Rotation alignment with eye angle
- Multiple glasses types support (regular, sunglasses, aviator, etc.)
- Alpha blending with anti-aliasing
- Real-time performance optimized for webcam

Technical Details:
- Uses Haar Cascade for eye detection
- Glasses width: ~2.5× inter-eye distance
- Bridge position: 40-50% down from face top
- Rotation computed from eye centerline angle
- Alpha compositing with boundary checking

Author: PCD Tubes ETS Team
"""

import cv2
import numpy as np
import logging
from typing import Tuple, Optional, Dict
from pathlib import Path

logger = logging.getLogger(__name__)


class GlassesOverlay:
    """
    Handles glasses overlay with precise eye-based positioning.
    """
    
    def __init__(self, 
                 glasses_path: Path,
                 scale_factor: float = 2.5,
                 y_offset_ratio: float = 0.35,
                 enable_rotation: bool = True,
                 min_confidence: float = 0.5):
        """
        Initialize glasses overlay system.
        
        Args:
            glasses_path: Path to glasses PNG with alpha channel
            scale_factor: Glasses width as multiple of inter-eye distance (default: 2.5)
            y_offset_ratio: Vertical position ratio from face top (0.35 = ~eyes level)
            enable_rotation: Enable eye-angle based rotation (default: True)
            min_confidence: Minimum confidence for eye detection (0-1)
        
        Example:
            >>> overlay = GlassesOverlay(Path("assets/glasses.png"))
            >>> result = overlay.apply(frame, face_box)
        """
        self.scale_factor = scale_factor
        self.y_offset_ratio = y_offset_ratio
        self.enable_rotation = enable_rotation
        self.min_confidence = min_confidence
        
        # Load glasses image
        self.glasses_image = cv2.imread(str(glasses_path), cv2.IMREAD_UNCHANGED)
        
        if self.glasses_image is None:
            raise ValueError(f"Failed to load glasses image from {glasses_path}")
        
        # Ensure glasses has alpha channel
        if len(self.glasses_image.shape) == 2:
            # Grayscale - convert to BGRA
            self.glasses_image = cv2.cvtColor(self.glasses_image, cv2.COLOR_GRAY2BGRA)
        elif self.glasses_image.shape[2] == 3:
            # BGR - add opaque alpha
            alpha = np.ones((self.glasses_image.shape[0], self.glasses_image.shape[1], 1), 
                          dtype=self.glasses_image.dtype) * 255
            self.glasses_image = np.concatenate([self.glasses_image, alpha], axis=2)
        elif self.glasses_image.shape[2] == 4:
            # Already BGRA
            pass
        else:
            raise ValueError(f"Unexpected glasses image format: {self.glasses_image.shape}")
        
        logger.info(f"Loaded glasses: {glasses_path} (size: {self.glasses_image.shape[:2]})")
        
        # Load eye cascade for detection
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
            self.eye_cascade = cv2.CascadeClassifier(cascade_path)
            
            if self.eye_cascade.empty():
                logger.warning("Eye cascade failed to load - trying alternative")
                # Try alternative path
                alt_path = Path(__file__).parent.parent / "assets" / "cascades" / "haarcascade_eye.xml"
                if alt_path.exists():
                    self.eye_cascade = cv2.CascadeClassifier(str(alt_path))
                    if self.eye_cascade.empty():
                        raise ValueError("Alternative eye cascade also failed")
                else:
                    raise ValueError("Eye cascade not found in alternative location")
            
            logger.info("Eye cascade loaded successfully")
        
        except Exception as e:
            logger.error(f"Failed to load eye cascade: {e}")
            logger.warning("Glasses overlay will use fallback positioning (no eye detection)")
            self.eye_cascade = None
            self.enable_rotation = False
    
    def detect_eyes(self, 
                   face_roi: np.ndarray,
                   face_box: Tuple[int, int, int, int]) -> Optional[Dict[str, Tuple[int, int]]]:
        """
        Detect eyes in face ROI and return their absolute coordinates.
        
        Args:
            face_roi: Face region (BGR or grayscale)
            face_box: Face bounding box (x, y, w, h) in original frame
        
        Returns:
            Dictionary with 'left_eye' and 'right_eye' as (x, y) tuples in frame coords,
            or None if detection fails
        
        Example:
            >>> eyes = overlay.detect_eyes(face_roi, (100, 50, 200, 200))
            >>> if eyes:
            ...     print(f"Left: {eyes['left_eye']}, Right: {eyes['right_eye']}")
        """
        if self.eye_cascade is None or not self.enable_rotation:
            return None
        
        try:
            # Convert to grayscale if needed
            if len(face_roi.shape) == 3:
                gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_roi
            
            # Detect eyes (search in upper half of face for better accuracy)
            face_h = face_roi.shape[0]
            upper_roi = gray[0:int(face_h * 0.6), :]  # Top 60% of face
            
            eyes = self.eye_cascade.detectMultiScale(
                upper_roi,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(20, 20),
                maxSize=(80, 80)
            )
            
            if len(eyes) < 2:
                logger.debug(f"Insufficient eyes detected: {len(eyes)}")
                return None
            
            # Sort by x-coordinate to separate left/right
            eyes_sorted = sorted(eyes, key=lambda e: e[0])
            
            # Take two most prominent eyes (largest area)
            if len(eyes_sorted) > 2:
                eyes_sorted = sorted(eyes_sorted, key=lambda e: e[2] * e[3], reverse=True)[:2]
                eyes_sorted = sorted(eyes_sorted, key=lambda e: e[0])  # Re-sort by x
            
            # Extract eye centers (in face ROI coordinates)
            left_eye_roi = eyes_sorted[0]
            right_eye_roi = eyes_sorted[1]
            
            left_center = (
                left_eye_roi[0] + left_eye_roi[2] // 2,
                left_eye_roi[1] + left_eye_roi[3] // 2
            )
            right_center = (
                right_eye_roi[0] + right_eye_roi[2] // 2,
                right_eye_roi[1] + right_eye_roi[3] // 2
            )
            
            # Convert to absolute frame coordinates
            fx, fy, fw, fh = face_box
            left_abs = (fx + left_center[0], fy + left_center[1])
            right_abs = (fx + right_center[0], fy + right_center[1])
            
            logger.debug(f"Eyes detected: left={left_abs}, right={right_abs}")
            
            return {
                'left_eye': left_abs,
                'right_eye': right_abs
            }
        
        except Exception as e:
            logger.debug(f"Eye detection error: {e}")
            return None
    
    def compute_rotation_angle(self, 
                              left_eye: Tuple[int, int], 
                              right_eye: Tuple[int, int]) -> float:
        """
        Compute rotation angle from eye positions.
        
        Args:
            left_eye: (x, y) of left eye center
            right_eye: (x, y) of right eye center
        
        Returns:
            Rotation angle in degrees (positive = counterclockwise)
        
        Example:
            >>> angle = overlay.compute_rotation_angle((100, 150), (200, 145))
            >>> print(f"Head tilt: {angle:.2f}°")
        """
        dx = right_eye[0] - left_eye[0]
        dy = right_eye[1] - left_eye[1]
        
        angle_rad = np.arctan2(dy, dx)
        angle_deg = np.degrees(angle_rad)
        
        logger.debug(f"Rotation angle: {angle_deg:.2f}°")
        return angle_deg
    
    def resize_and_rotate_glasses(self,
                                 glasses: np.ndarray,
                                 target_width: int,
                                 angle: float = 0.0) -> np.ndarray:
        """
        Resize and rotate glasses image.
        
        Args:
            glasses: Original glasses image (H, W, 4)
            target_width: Target width in pixels
            angle: Rotation angle in degrees
        
        Returns:
            Transformed glasses image (H', W', 4)
        """
        # Compute aspect-preserving height
        orig_h, orig_w = glasses.shape[:2]
        aspect_ratio = orig_h / orig_w
        target_height = int(target_width * aspect_ratio)
        
        # Resize
        resized = cv2.resize(glasses, (target_width, target_height), 
                           interpolation=cv2.INTER_LINEAR)
        
        # Rotate if needed
        if abs(angle) > 0.5:  # Only rotate if angle significant
            center = (target_width // 2, target_height // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            
            # Compute new bounding box
            cos = np.abs(rotation_matrix[0, 0])
            sin = np.abs(rotation_matrix[0, 1])
            new_w = int((target_height * sin) + (target_width * cos))
            new_h = int((target_height * cos) + (target_width * sin))
            
            # Adjust translation
            rotation_matrix[0, 2] += (new_w / 2) - center[0]
            rotation_matrix[1, 2] += (new_h / 2) - center[1]
            
            # Rotate with alpha preservation
            rotated = cv2.warpAffine(resized, rotation_matrix, (new_w, new_h),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=(0, 0, 0, 0))
            return rotated
        
        return resized
    
    def apply(self,
             frame: np.ndarray,
             face_box: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Apply glasses overlay to frame.
        
        Args:
            frame: Input frame (BGR format)
            face_box: Face bounding box (x, y, w, h)
        
        Returns:
            Frame with glasses overlay
        
        Example:
            >>> overlay = GlassesOverlay(Path("glasses.png"))
            >>> result = overlay.apply(frame, (100, 50, 200, 250))
        """
        fx, fy, fw, fh = face_box
        
        # Extract face ROI
        face_roi = frame[fy:fy+fh, fx:fx+fw]
        
        # Detect eyes
        eyes = self.detect_eyes(face_roi, face_box)
        
        if eyes is not None:
            # Use eye-based positioning
            left_eye = eyes['left_eye']
            right_eye = eyes['right_eye']
            
            # Compute inter-eye distance
            eye_distance = np.sqrt((right_eye[0] - left_eye[0])**2 + 
                                  (right_eye[1] - left_eye[1])**2)
            
            # Glasses width as multiple of eye distance
            glasses_width = int(eye_distance * self.scale_factor)
            
            # Compute rotation angle
            if self.enable_rotation:
                angle = self.compute_rotation_angle(left_eye, right_eye)
            else:
                angle = 0.0
            
            # Resize and rotate glasses
            glasses_resized = self.resize_and_rotate_glasses(
                self.glasses_image, glasses_width, angle
            )
            
            # Position glasses centered between eyes
            eye_center_x = (left_eye[0] + right_eye[0]) // 2
            eye_center_y = (left_eye[1] + right_eye[1]) // 2
            
            # Offset glasses bridge to nose level (slightly below eyes)
            glasses_h, glasses_w = glasses_resized.shape[:2]
            glasses_x = eye_center_x - glasses_w // 2
            glasses_y = eye_center_y - int(glasses_h * 0.4)  # Bridge at 40% from top
        
        else:
            # Fallback: center glasses on face without eye detection
            logger.debug("Using fallback positioning (no eyes detected)")
            
            # Glasses width as fraction of face width
            glasses_width = int(fw * 0.8)
            
            # No rotation
            glasses_resized = self.resize_and_rotate_glasses(
                self.glasses_image, glasses_width, 0.0
            )
            
            # Center horizontally, position vertically at eye level
            glasses_h, glasses_w = glasses_resized.shape[:2]
            glasses_x = fx + (fw - glasses_w) // 2
            glasses_y = fy + int(fh * self.y_offset_ratio) - glasses_h // 2
        
        # Overlay glasses with alpha blending
        result = self._alpha_blend(frame, glasses_resized, glasses_x, glasses_y)
        
        return result
    
    def _alpha_blend(self,
                    background: np.ndarray,
                    foreground: np.ndarray,
                    x: int,
                    y: int) -> np.ndarray:
        """
        Alpha blend foreground onto background at position (x, y).
        
        Args:
            background: Background image (BGR)
            foreground: Foreground image with alpha (BGRA)
            x: X position of top-left corner
            y: Y position of top-left corner
        
        Returns:
            Blended image
        """
        bg_h, bg_w = background.shape[:2]
        fg_h, fg_w = foreground.shape[:2]
        
        # Compute valid overlay region (clamp to background bounds)
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(bg_w, x + fg_w)
        y2 = min(bg_h, y + fg_h)
        
        # Check if overlay is completely out of bounds
        if x1 >= x2 or y1 >= y2:
            logger.debug(f"Glasses overlay out of bounds: ({x}, {y})")
            return background
        
        # Compute corresponding region in foreground
        fg_x1 = x1 - x
        fg_y1 = y1 - y
        fg_x2 = fg_x1 + (x2 - x1)
        fg_y2 = fg_y1 + (y2 - y1)
        
        # Extract regions
        bg_region = background[y1:y2, x1:x2]
        fg_region = foreground[fg_y1:fg_y2, fg_x1:fg_x2]
        
        # Extract alpha channel and normalize to [0, 1]
        alpha = fg_region[:, :, 3:4].astype(float) / 255.0
        
        # Extract BGR channels
        fg_bgr = fg_region[:, :, :3]
        
        # Alpha blending: result = alpha * fg + (1 - alpha) * bg
        blended = (alpha * fg_bgr + (1 - alpha) * bg_region).astype(np.uint8)
        
        # Create output (copy of background)
        result = background.copy()
        result[y1:y2, x1:x2] = blended
        
        return result


def create_sample_glasses(output_path: Path,
                         width: int = 400,
                         height: int = 120,
                         style: str = "classic") -> None:
    """
    Create a sample glasses PNG with alpha channel for testing.
    
    Args:
        output_path: Where to save the glasses PNG
        width: Glasses width in pixels
        height: Glasses height in pixels
        style: Glasses style ("classic", "sunglasses", "aviator")
    
    Example:
        >>> create_sample_glasses(Path("assets/glasses.png"), style="sunglasses")
    """
    # Create transparent canvas
    glasses = np.zeros((height, width, 4), dtype=np.uint8)
    
    # Frame parameters
    frame_thickness = 3
    lens_radius = height // 3
    bridge_width = width // 8
    
    # Colors based on style
    if style == "sunglasses":
        frame_color = (30, 30, 30, 255)  # Dark gray/black
        lens_color = (50, 50, 50, 180)    # Semi-transparent dark
    elif style == "aviator":
        frame_color = (60, 120, 180, 255)  # Gold-ish
        lens_color = (100, 150, 150, 120)  # Light tint
    else:  # classic
        frame_color = (40, 40, 40, 255)   # Black
        lens_color = (200, 220, 240, 60)  # Very light blue tint
    
    # Left lens center
    left_center = (width // 4, height // 2)
    
    # Right lens center
    right_center = (3 * width // 4, height // 2)
    
    # Draw left lens
    cv2.circle(glasses, left_center, lens_radius, lens_color, -1, lineType=cv2.LINE_AA)
    cv2.circle(glasses, left_center, lens_radius, frame_color, frame_thickness, lineType=cv2.LINE_AA)
    
    # Draw right lens
    cv2.circle(glasses, right_center, lens_radius, lens_color, -1, lineType=cv2.LINE_AA)
    cv2.circle(glasses, right_center, lens_radius, frame_color, frame_thickness, lineType=cv2.LINE_AA)
    
    # Draw bridge
    bridge_start = (left_center[0] + lens_radius, left_center[1])
    bridge_end = (right_center[0] - lens_radius, right_center[1])
    cv2.line(glasses, bridge_start, bridge_end, frame_color, frame_thickness, lineType=cv2.LINE_AA)
    
    # Draw left temple (arm)
    temple_left_start = (left_center[0] - lens_radius, left_center[1])
    temple_left_end = (5, left_center[1])
    cv2.line(glasses, temple_left_start, temple_left_end, frame_color, frame_thickness, lineType=cv2.LINE_AA)
    
    # Draw right temple (arm)
    temple_right_start = (right_center[0] + lens_radius, right_center[1])
    temple_right_end = (width - 5, right_center[1])
    cv2.line(glasses, temple_right_start, temple_right_end, frame_color, frame_thickness, lineType=cv2.LINE_AA)
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), glasses)
    logger.info(f"Created sample {style} glasses at {output_path}")


if __name__ == "__main__":
    # Test glasses creation
    logging.basicConfig(level=logging.INFO)
    
    test_dir = Path("test_glasses_output")
    test_dir.mkdir(exist_ok=True)
    
    # Create different styles
    create_sample_glasses(test_dir / "classic.png", style="classic")
    create_sample_glasses(test_dir / "sunglasses.png", style="sunglasses")
    create_sample_glasses(test_dir / "aviator.png", style="aviator")
    
    print(f"Sample glasses created in {test_dir}/")
