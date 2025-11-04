"""
Inference pipeline for face detection on images and video.
Includes ROI proposal, feature extraction, SVM classification, and NMS.
"""

from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

from .utils import setup_logger, timing_decorator, non_max_suppression
from .dataset import DatasetLoader
from .features import FeaturePipeline
from .train import SVMTrainer


logger = setup_logger(__name__)


class FaceDetector:
    """
    Complete face detection pipeline using ORB+SVM.
    """
    
    def __init__(self,
                 feature_pipeline: FeaturePipeline,
                 svm_trainer: SVMTrainer,
                 dataset_loader: DatasetLoader,
                 nms_threshold: float = 0.3,
                 confidence_threshold: float = 0.0):
        """
        Initialize face detector.
        
        Args:
            feature_pipeline: Trained feature extraction pipeline
            svm_trainer: Trained SVM classifier
            dataset_loader: Dataset loader for ROI proposal
            nms_threshold: IoU threshold for NMS (default: 0.3)
            confidence_threshold: Minimum SVM decision score (default: 0.0)
        """
        self.feature_pipeline = feature_pipeline
        self.svm_trainer = svm_trainer
        self.dataset_loader = dataset_loader
        self.nms_threshold = nms_threshold
        self.confidence_threshold = confidence_threshold
        
        logger.info(f"Initialized FaceDetector (NMS={nms_threshold}, conf_thresh={confidence_threshold})")
    
    @timing_decorator
    def detect_faces(self, image: np.ndarray) -> Tuple[List[Tuple[int, int, int, int]], List[float]]:
        """
        Detect faces in an image.
        
        Args:
            image: Input image (BGR or grayscale)
            
        Returns:
            Tuple of (face_boxes, confidence_scores)
            face_boxes: List of (x, y, w, h) bounding boxes
            confidence_scores: SVM decision function values
        """
        # Step 1: Propose face ROIs using Haar Cascade
        proposed_boxes = self.dataset_loader.propose_face_rois(image)
        
        if len(proposed_boxes) == 0:
            return [], []
        
        logger.debug(f"Proposed {len(proposed_boxes)} candidate boxes")
        
        # Step 2: Extract ROIs and compute features
        rois = []
        valid_boxes = []
        
        for box in proposed_boxes:
            try:
                roi = self.dataset_loader.extract_roi(image, box)
                rois.append(roi)
                valid_boxes.append(box)
            except Exception as e:
                logger.warning(f"Failed to extract ROI {box}: {e}")
        
        if len(rois) == 0:
            return [], []
        
        rois = np.array(rois)
        
        # Step 3: Extract ORB + BoVW features
        features = self.feature_pipeline.transform(rois)
        
        # Step 4: Classify with SVM
        scores = self.svm_trainer.decision_function(features)
        predictions = (scores > self.confidence_threshold).astype(int)
        
        # Step 5: Filter positive detections
        face_boxes = []
        face_scores = []
        
        for i, (box, pred, score) in enumerate(zip(valid_boxes, predictions, scores)):
            if pred == 1:
                face_boxes.append(box)
                face_scores.append(float(score))
        
        logger.debug(f"SVM classified {len(face_boxes)}/{len(valid_boxes)} as faces")
        
        # Step 6: Apply NMS
        if len(face_boxes) > 1:
            keep_indices = non_max_suppression(face_boxes, face_scores, self.nms_threshold)
            face_boxes = [face_boxes[i] for i in keep_indices]
            face_scores = [face_scores[i] for i in keep_indices]
        
        logger.debug(f"After NMS: {len(face_boxes)} faces")
        
        return face_boxes, face_scores
    
    def detect_faces_video(self, 
                          video_path: Path,
                          output_path: Optional[Path] = None,
                          show: bool = True,
                          max_frames: Optional[int] = None) -> None:
        """
        Detect faces in video file.
        
        Args:
            video_path: Path to input video
            output_path: Optional path to save output video
            show: Whether to display video while processing
            max_frames: Maximum number of frames to process (None = all)
        """
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")
        
        # Video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Detect faces
                boxes, scores = self.detect_faces(frame)
                
                # Draw boxes
                for box, score in zip(boxes, scores):
                    x, y, w, h = box
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame, f"{score:.2f}", (x, y - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Display frame info
                cv2.putText(frame, f"Frame: {frame_count} | Faces: {len(boxes)}", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Write frame
                if writer:
                    writer.write(frame)
                
                # Show frame
                if show:
                    cv2.imshow('Face Detection', frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                frame_count += 1
                
                if max_frames and frame_count >= max_frames:
                    break
                
                if frame_count % 30 == 0:
                    logger.info(f"Processed {frame_count}/{total_frames} frames")
        
        finally:
            cap.release()
            if writer:
                writer.release()
            if show:
                cv2.destroyAllWindows()
        
        logger.info(f"Processed {frame_count} frames")
        if output_path:
            logger.info(f"Saved output to {output_path}")


def load_detector(models_dir: Path,
                 cascade_path: Optional[str] = None,
                 nms_threshold: float = 0.3,
                 confidence_threshold: float = 0.0) -> FaceDetector:
    """
    Load trained face detector from disk.
    
    Args:
        models_dir: Directory containing trained models
        cascade_path: Optional path to Haar Cascade
        nms_threshold: IoU threshold for NMS
        confidence_threshold: Minimum confidence for detection
        
    Returns:
        Loaded FaceDetector instance
    """
    logger.info(f"Loading detector from {models_dir}...")
    
    # Load configuration
    config_path = models_dir / 'config.json'
    if config_path.exists():
        import json
        with open(config_path, 'r') as f:
            config = json.load(f)
        logger.info(f"Loaded config: {config}")
        n_features = config.get('n_features', 500)
        n_clusters = config.get('n_clusters', 256)
        roi_size = tuple(config.get('roi_size', [128, 128]))
        svm_type = config.get('svm_type', 'linear')
    else:
        logger.warning("Config not found, using defaults")
        n_features = 500
        n_clusters = 256
        roi_size = (128, 128)
        svm_type = 'linear'
    
    # Initialize components
    dataset_loader = DatasetLoader(cascade_path=cascade_path, roi_size=roi_size)
    feature_pipeline = FeaturePipeline(n_features=n_features, n_clusters=n_clusters)
    svm_trainer = SVMTrainer(svm_type=svm_type)
    
    # Load trained models
    feature_pipeline.load_codebook(models_dir / 'codebook.pkl')
    svm_trainer.load_model(models_dir / 'svm.pkl', models_dir / 'scaler.pkl')
    
    # Create detector
    detector = FaceDetector(
        feature_pipeline=feature_pipeline,
        svm_trainer=svm_trainer,
        dataset_loader=dataset_loader,
        nms_threshold=nms_threshold,
        confidence_threshold=confidence_threshold
    )
    
    logger.info("Detector loaded successfully")
    return detector
