#!/usr/bin/env python3
"""
SVM+ORB Face Detector with Hat Overlay - Main CLI Application

Usage:
    python app.py train --pos_dir data/faces --neg_dir data/non_faces
    python app.py eval --report reports/metrics.json
    python app.py infer --image input.jpg --out output.jpg
    python app.py webcam --camera 0 --hat assets/hat.png
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from pipelines.utils import setup_logger, set_random_seed, save_config, FPSCounter
from pipelines.dataset import prepare_dataset, DatasetLoader
from pipelines.features import FeaturePipeline
from pipelines.train import SVMTrainer
from pipelines.infer import load_detector, FaceDetector
from pipelines.overlay import HatOverlay, create_sample_hat


logger = setup_logger("app")


def cmd_train(args):
    """
    Train codebook and SVM classifier.
    """
    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE")
    logger.info("=" * 60)
    
    # Set random seed
    set_random_seed(args.seed)
    
    # Prepare dataset
    logger.info(f"Loading dataset from {args.pos_dir} and {args.neg_dir}")
    X, y = prepare_dataset(
        Path(args.pos_dir),
        Path(args.neg_dir),
        roi_size=(args.roi_size, args.roi_size),
        cascade_path=args.cascade if args.cascade else None
    )
    
    logger.info(f"Dataset prepared: {len(X)} samples")
    
    # Split dataset
    loader = DatasetLoader()
    splits = loader.split_dataset(X, y, random_state=args.seed)
    
    X_train, y_train = splits['train']
    X_val, y_val = splits['val']
    X_test, y_test = splits['test']
    
    # Initialize feature pipeline
    feature_pipeline = FeaturePipeline(
        n_features=args.n_features,
        n_clusters=args.k,
        max_descriptors=args.max_desc
    )
    
    # Extract features
    logger.info("Extracting features from training set...")
    X_train_features = feature_pipeline.fit_transform(X_train)
    
    logger.info("Extracting features from validation set...")
    X_val_features = feature_pipeline.transform(X_val)
    
    logger.info("Extracting features from test set...")
    X_test_features = feature_pipeline.transform(X_test)
    
    # Train SVM
    logger.info(f"Training SVM (type={args.svm}, C={args.C})...")
    svm_trainer = SVMTrainer(svm_type=args.svm, random_state=args.seed)
    
    if args.C > 0:
        # Use fixed C value
        param_grid = {'C': [args.C]}
    else:
        # Grid search
        param_grid = None
    
    svm_trainer.train(X_train_features, y_train, X_val_features, y_val, param_grid)
    
    # Save models
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    
    feature_pipeline.save_codebook(models_dir / 'codebook.pkl')
    svm_trainer.save_model(models_dir / 'svm.pkl', models_dir / 'scaler.pkl')
    
    # Save configuration
    config = {
        'n_features': args.n_features,
        'n_clusters': args.k,
        'roi_size': [args.roi_size, args.roi_size],
        'svm_type': args.svm,
        'best_params': svm_trainer.best_params,
        'seed': args.seed
    }
    save_config(config, models_dir / 'config.json')
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    metrics = svm_trainer.evaluate(
        X_test_features, 
        y_test,
        save_report=models_dir / 'test_metrics.json',
        save_curves=models_dir / 'test_curves.png'
    )
    
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETED")
    logger.info(f"Models saved to {models_dir}")
    logger.info(f"Test Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Test F1: {metrics['f1']:.4f}")
    logger.info(f"Test ROC-AUC: {metrics.get('roc_auc', 0):.4f}")
    logger.info("=" * 60)


def cmd_eval(args):
    """
    Evaluate trained model on test set.
    """
    logger.info("=" * 60)
    logger.info("EVALUATION")
    logger.info("=" * 60)
    
    models_dir = Path(args.models_dir)
    
    # Load configuration
    import json
    with open(models_dir / 'config.json', 'r') as f:
        config = json.load(f)
    
    # Prepare dataset
    logger.info(f"Loading dataset from {args.pos_dir} and {args.neg_dir}")
    X, y = prepare_dataset(
        Path(args.pos_dir),
        Path(args.neg_dir),
        roi_size=tuple(config['roi_size']),
        cascade_path=args.cascade if args.cascade else None
    )
    
    # Split dataset
    loader = DatasetLoader()
    splits = loader.split_dataset(X, y, random_state=config['seed'])
    X_test, y_test = splits['test']
    
    # Load feature pipeline
    feature_pipeline = FeaturePipeline(
        n_features=config['n_features'],
        n_clusters=config['n_clusters']
    )
    feature_pipeline.load_codebook(models_dir / 'codebook.pkl')
    
    # Extract features
    logger.info("Extracting features from test set...")
    X_test_features = feature_pipeline.transform(X_test)
    
    # Load SVM
    svm_trainer = SVMTrainer(svm_type=config['svm_type'])
    svm_trainer.load_model(models_dir / 'svm.pkl', models_dir / 'scaler.pkl')
    
    # Evaluate
    report_path = Path(args.report) if args.report else None
    curves_path = Path(args.pr) if args.pr else None
    
    metrics = svm_trainer.evaluate(
        X_test_features, 
        y_test,
        save_report=report_path,
        save_curves=curves_path
    )
    
    logger.info("=" * 60)
    logger.info("EVALUATION COMPLETED")
    logger.info("=" * 60)


def cmd_infer(args):
    """
    Run inference on image(s).
    """
    logger.info("=" * 60)
    logger.info("INFERENCE")
    logger.info("=" * 60)
    
    # Load detector
    detector = load_detector(
        Path(args.models_dir),
        cascade_path=args.cascade if args.cascade else None,
        nms_threshold=args.nms_threshold,
        confidence_threshold=args.conf_threshold
    )
    
    # Load hat overlay if specified
    hat_overlay = None
    if args.hat:
        hat_overlay = HatOverlay(
            Path(args.hat),
            scale_factor=args.hat_scale,
            y_offset_ratio=args.hat_offset,
            enable_rotation=not args.no_rotation
        )
    
    # Process image
    image_path = Path(args.image)
    logger.info(f"Processing {image_path}...")
    
    image = cv2.imread(str(image_path))
    if image is None:
        logger.error(f"Failed to load image: {image_path}")
        return
    
    # Detect faces
    boxes, scores = detector.detect_faces(image)
    logger.info(f"Detected {len(boxes)} face(s)")
    
    # Draw boxes
    result = image.copy()
    for box, score in zip(boxes, scores):
        x, y, w, h = box
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(result, f"{score:.2f}", (x, y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Apply hats if specified
    if hat_overlay:
        logger.info("Applying hat overlays...")
        result = hat_overlay.apply_hats(result, boxes)
    
    # Save output
    if args.out:
        output_path = Path(args.out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), result)
        logger.info(f"Saved result to {output_path}")
    
    # Show result
    if args.show:
        cv2.imshow('Face Detection', result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    logger.info("=" * 60)


def cmd_webcam(args):
    """
    Run real-time face detection on webcam with hat overlay.
    """
    logger.info("=" * 60)
    logger.info("WEBCAM MODE")
    logger.info("=" * 60)
    
    # Load detector
    detector = load_detector(
        Path(args.models_dir),
        cascade_path=args.cascade if args.cascade else None,
        nms_threshold=args.nms_threshold,
        confidence_threshold=args.conf_threshold
    )
    
    # Load hat overlay
    hat_overlay = None
    show_hat = True
    
    if args.hat:
        hat_overlay = HatOverlay(
            Path(args.hat),
            scale_factor=args.hat_scale,
            y_offset_ratio=args.hat_offset,
            enable_rotation=not args.no_rotation
        )
    
    # Open webcam
    cap = cv2.VideoCapture(args.camera)
    
    if not cap.isOpened():
        logger.error(f"Failed to open camera {args.camera}")
        return
    
    logger.info(f"Opened camera {args.camera}")
    logger.info("Controls:")
    logger.info("  'h' - Toggle hat overlay")
    logger.info("  'q' - Quit")
    
    fps_counter = FPSCounter(window_size=30)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect faces
            boxes, scores = detector.detect_faces(frame)
            
            # Draw boxes
            for box, score in zip(boxes, scores):
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{score:.2f}", (x, y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Apply hats
            if hat_overlay and show_hat and len(boxes) > 0:
                frame = hat_overlay.apply_hats(frame, boxes)
            
            # Update FPS
            fps = fps_counter.update()
            
            # Display info
            cv2.putText(frame, f"FPS: {fps:.1f} | Faces: {len(boxes)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if hat_overlay:
                status = "ON" if show_hat else "OFF"
                cv2.putText(frame, f"Hat: {status} (press 'h' to toggle)", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show frame
            if args.show:
                cv2.imshow('Webcam - Face Detection', frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('h'):
                show_hat = not show_hat
                logger.info(f"Hat overlay: {'ON' if show_hat else 'OFF'}")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
    
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="SVM+ORB Face Detector with Hat Overlay",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train codebook and SVM')
    train_parser.add_argument('--pos_dir', type=str, required=True, 
                            help='Directory with positive face samples')
    train_parser.add_argument('--neg_dir', type=str, required=True,
                            help='Directory with negative non-face samples')
    train_parser.add_argument('--models_dir', type=str, default='svm_orb_hat/models',
                            help='Directory to save trained models')
    train_parser.add_argument('--cascade', type=str, default=None,
                            help='Path to Haar Cascade XML (uses default if not specified)')
    train_parser.add_argument('--roi_size', type=int, default=128,
                            help='ROI size for feature extraction (default: 128)')
    train_parser.add_argument('--n_features', type=int, default=500,
                            help='Number of ORB keypoints (default: 500)')
    train_parser.add_argument('--k', type=int, default=256,
                            help='Number of visual words in codebook (default: 256)')
    train_parser.add_argument('--max_desc', type=int, default=200000,
                            help='Max descriptors for codebook training (default: 200000)')
    train_parser.add_argument('--svm', type=str, choices=['linear', 'rbf'], default='linear',
                            help='SVM kernel type (default: linear)')
    train_parser.add_argument('--C', type=float, default=0,
                            help='SVM regularization parameter (0 = grid search, default: 0)')
    train_parser.add_argument('--seed', type=int, default=42,
                            help='Random seed (default: 42)')
    
    # Eval command
    eval_parser = subparsers.add_parser('eval', help='Evaluate trained model')
    eval_parser.add_argument('--pos_dir', type=str, required=True,
                           help='Directory with positive face samples')
    eval_parser.add_argument('--neg_dir', type=str, required=True,
                           help='Directory with negative non-face samples')
    eval_parser.add_argument('--models_dir', type=str, default='svm_orb_hat/models',
                           help='Directory with trained models')
    eval_parser.add_argument('--cascade', type=str, default=None,
                           help='Path to Haar Cascade XML')
    eval_parser.add_argument('--report', type=str, default=None,
                           help='Path to save metrics JSON report')
    eval_parser.add_argument('--pr', type=str, default=None,
                           help='Path to save PR/ROC curves plot')
    
    # Infer command
    infer_parser = subparsers.add_parser('infer', help='Run inference on image')
    infer_parser.add_argument('--image', type=str, required=True,
                            help='Input image path')
    infer_parser.add_argument('--out', type=str, default=None,
                            help='Output image path')
    infer_parser.add_argument('--models_dir', type=str, default='svm_orb_hat/models',
                            help='Directory with trained models')
    infer_parser.add_argument('--cascade', type=str, default=None,
                            help='Path to Haar Cascade XML')
    infer_parser.add_argument('--hat', type=str, default=None,
                            help='Path to hat PNG with alpha channel')
    infer_parser.add_argument('--hat_scale', type=float, default=1.2,
                            help='Hat scale relative to face width (default: 1.2)')
    infer_parser.add_argument('--hat_offset', type=float, default=-0.1,
                            help='Hat vertical offset ratio (default: -0.1)')
    infer_parser.add_argument('--no_rotation', action='store_true',
                            help='Disable eye-based hat rotation')
    infer_parser.add_argument('--nms_threshold', type=float, default=0.3,
                            help='NMS IoU threshold (default: 0.3)')
    infer_parser.add_argument('--conf_threshold', type=float, default=0.0,
                            help='Confidence threshold (default: 0.0)')
    infer_parser.add_argument('--show', action='store_true',
                            help='Display result')
    
    # Webcam command
    webcam_parser = subparsers.add_parser('webcam', help='Run on webcam')
    webcam_parser.add_argument('--camera', type=int, default=0,
                             help='Camera index (default: 0)')
    webcam_parser.add_argument('--models_dir', type=str, default='svm_orb_hat/models',
                             help='Directory with trained models')
    webcam_parser.add_argument('--cascade', type=str, default=None,
                             help='Path to Haar Cascade XML')
    webcam_parser.add_argument('--hat', type=str, default=None,
                             help='Path to hat PNG with alpha channel')
    webcam_parser.add_argument('--hat_scale', type=float, default=1.2,
                             help='Hat scale relative to face width (default: 1.2)')
    webcam_parser.add_argument('--hat_offset', type=float, default=-0.1,
                             help='Hat vertical offset ratio (default: -0.1)')
    webcam_parser.add_argument('--no_rotation', action='store_true',
                             help='Disable eye-based hat rotation')
    webcam_parser.add_argument('--nms_threshold', type=float, default=0.3,
                             help='NMS IoU threshold (default: 0.3)')
    webcam_parser.add_argument('--conf_threshold', type=float, default=0.0,
                             help='Confidence threshold (default: 0.0)')
    webcam_parser.add_argument('--show', action='store_true', default=True,
                             help='Display webcam feed')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Execute command
    if args.command == 'train':
        cmd_train(args)
    elif args.command == 'eval':
        cmd_eval(args)
    elif args.command == 'infer':
        cmd_infer(args)
    elif args.command == 'webcam':
        cmd_webcam(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
