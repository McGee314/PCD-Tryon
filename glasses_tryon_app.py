#!/usr/bin/env python3
"""
Glasses Virtual Try-On Application

Complete CLI application for face detection with SVM+ORB and glasses overlay.

Commands:
    train      - Train SVM classifier on face dataset
    eval       - Evaluate model on test set
    infer      - Run inference on single image
    webcam     - Real-time glasses try-on on webcam
    create-glasses - Generate sample glasses PNG assets

Examples:
    # Train model
    python glasses_tryon_app.py train --pos_dir data/faces --neg_dir data/non_faces

    # Evaluate model
    python glasses_tryon_app.py eval --report results/metrics.json

    # Try glasses on image
    python glasses_tryon_app.py infer --image test.jpg --glasses assets/sunglasses.png --out result.jpg

    # Real-time webcam with glasses
    python glasses_tryon_app.py webcam --camera 0 --glasses assets/glasses.png

    # Create sample glasses
    python glasses_tryon_app.py create-glasses --style sunglasses --out assets/sunglasses.png

Author: PCD Tubes ETS Team
"""

import sys
import argparse
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from svm_orb_hat.pipelines import (
    utils,
    dataset,
    features,
    train as train_module,
    infer
)
from svm_orb_hat.pipelines.glasses_overlay import GlassesOverlay, create_sample_glasses


def setup_argparse() -> argparse.ArgumentParser:
    """
    Setup command-line argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Glasses Virtual Try-On with SVM+ORB Face Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    # ====== TRAIN COMMAND ======
    train_parser = subparsers.add_parser('train', help='Train SVM face classifier')
    train_parser.add_argument('--pos_dir', type=str, required=True,
                            help='Directory with positive face images')
    train_parser.add_argument('--neg_dir', type=str, required=True,
                            help='Directory with negative non-face images')
    train_parser.add_argument('--output_dir', type=str, default='models',
                            help='Output directory for trained models (default: models)')
    train_parser.add_argument('--k', type=int, default=256,
                            help='Codebook size (k-means clusters) (default: 256)')
    train_parser.add_argument('--svm_type', type=str, default='linear',
                            choices=['linear', 'rbf'],
                            help='SVM kernel type (default: linear)')
    train_parser.add_argument('--C', type=float, default=1.0,
                            help='SVM regularization parameter (default: 1.0)')
    train_parser.add_argument('--max_desc', type=int, default=100000,
                            help='Max descriptors for codebook (default: 100000)')
    train_parser.add_argument('--test_size', type=float, default=0.15,
                            help='Test set fraction (default: 0.15)')
    train_parser.add_argument('--val_size', type=float, default=0.15,
                            help='Validation set fraction (default: 0.15)')
    train_parser.add_argument('--seed', type=int, default=42,
                            help='Random seed (default: 42)')
    
    # ====== EVAL COMMAND ======
    eval_parser = subparsers.add_parser('eval', help='Evaluate trained model')
    eval_parser.add_argument('--models_dir', type=str, default='models',
                           help='Directory with trained models (default: models)')
    eval_parser.add_argument('--report', type=str, default=None,
                           help='Save metrics report to JSON file')
    eval_parser.add_argument('--pr_curve', type=str, default=None,
                           help='Save precision-recall curve plot')
    eval_parser.add_argument('--conf_matrix', type=str, default=None,
                           help='Save confusion matrix plot')
    
    # ====== INFER COMMAND ======
    infer_parser = subparsers.add_parser('infer', help='Run inference on image')
    infer_parser.add_argument('--image', type=str, required=True,
                            help='Input image path')
    infer_parser.add_argument('--glasses', type=str, required=True,
                            help='Glasses PNG path (with alpha channel)')
    infer_parser.add_argument('--out', type=str, default='output.jpg',
                            help='Output image path (default: output.jpg)')
    infer_parser.add_argument('--models_dir', type=str, default='models',
                            help='Directory with trained models (default: models)')
    infer_parser.add_argument('--conf', type=float, default=0.5,
                            help='Face detection confidence threshold (default: 0.5)')
    infer_parser.add_argument('--nms', type=float, default=0.3,
                            help='NMS IoU threshold (default: 0.3)')
    infer_parser.add_argument('--scale_factor', type=float, default=2.5,
                            help='Glasses width as multiple of eye distance (default: 2.5)')
    infer_parser.add_argument('--no_boxes', action='store_true',
                            help='Hide face detection boxes')
    
    # ====== WEBCAM COMMAND ======
    webcam_parser = subparsers.add_parser('webcam', help='Real-time webcam glasses try-on')
    webcam_parser.add_argument('--camera', type=int, default=0,
                             help='Camera device index (default: 0)')
    webcam_parser.add_argument('--glasses', type=str, required=True,
                             help='Glasses PNG path (with alpha channel)')
    webcam_parser.add_argument('--models_dir', type=str, default='models',
                             help='Directory with trained models (default: models)')
    webcam_parser.add_argument('--conf', type=float, default=0.5,
                             help='Face detection confidence threshold (default: 0.5)')
    webcam_parser.add_argument('--nms', type=float, default=0.3,
                             help='NMS IoU threshold (default: 0.3)')
    webcam_parser.add_argument('--scale_factor', type=float, default=2.5,
                             help='Glasses width as multiple of eye distance (default: 2.5)')
    webcam_parser.add_argument('--show_boxes', action='store_true',
                             help='Show face detection boxes')
    webcam_parser.add_argument('--show_fps', action='store_true',
                             help='Show FPS counter')
    
    # ====== CREATE-GLASSES COMMAND ======
    create_parser = subparsers.add_parser('create-glasses', help='Generate sample glasses PNG')
    create_parser.add_argument('--style', type=str, default='classic',
                             choices=['classic', 'sunglasses', 'aviator'],
                             help='Glasses style (default: classic)')
    create_parser.add_argument('--out', type=str, required=True,
                             help='Output PNG path')
    create_parser.add_argument('--width', type=int, default=400,
                             help='Glasses width in pixels (default: 400)')
    create_parser.add_argument('--height', type=int, default=120,
                             help='Glasses height in pixels (default: 120)')
    
    return parser


def cmd_train(args):
    """Execute train command."""
    logger = logging.getLogger(__name__)
    logger.info("="*60)
    logger.info("TRAINING SVM FACE CLASSIFIER")
    logger.info("="*60)
    
    # Set seed for reproducibility
    utils.set_seed(args.seed)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Positive images: {args.pos_dir}")
    logger.info(f"Negative images: {args.neg_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Codebook size: {args.k}")
    logger.info(f"SVM type: {args.svm_type}")
    
    # Load images
    logger.info("\n[1/5] Loading images...")
    pos_images = dataset.load_images_from_dir(args.pos_dir)
    neg_images = dataset.load_images_from_dir(args.neg_dir)
    
    logger.info(f"Loaded {len(pos_images)} positive images")
    logger.info(f"Loaded {len(neg_images)} negative images")
    
    # Propose face ROIs
    logger.info("\n[2/5] Proposing face ROIs...")
    pos_rois = dataset.propose_face_rois(pos_images, scale_factor=1.1, min_neighbors=3)
    neg_rois = dataset.generate_negative_samples(neg_images, num_samples=len(pos_rois) * 2)
    
    logger.info(f"Positive ROIs: {len(pos_rois)}")
    logger.info(f"Negative ROIs: {len(neg_rois)}")
    
    # Split dataset
    logger.info("\n[3/5] Splitting dataset...")
    splits = dataset.split_dataset(
        pos_rois, neg_rois,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed,
        output_path=output_dir / "splits.json"
    )
    
    # Extract ORB descriptors
    logger.info("\n[4/5] Extracting ORB descriptors...")
    train_desc = features.batch_extract_orb(splits['train']['rois'])
    
    # Build codebook
    logger.info(f"Building codebook with k={args.k}...")
    codebook = features.build_codebook(train_desc, k=args.k, max_desc=args.max_desc)
    codebook_path = output_dir / "codebook.pkl"
    features.save_codebook(codebook, codebook_path)
    logger.info(f"Codebook saved to {codebook_path}")
    
    # Encode BoVW features
    logger.info("Encoding training set with BoVW...")
    X_train = features.encode_bovw(splits['train']['rois'], codebook)
    y_train = np.array(splits['train']['labels'])
    
    logger.info("Encoding validation set...")
    X_val = features.encode_bovw(splits['val']['rois'], codebook)
    y_val = np.array(splits['val']['labels'])
    
    logger.info("Encoding test set...")
    X_test = features.encode_bovw(splits['test']['rois'], codebook)
    y_test = np.array(splits['test']['labels'])
    
    # Train SVM
    logger.info(f"\n[5/5] Training {args.svm_type.upper()} SVM...")
    svm, scaler, metrics = train_module.train_svm(
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        svm_type=args.svm_type,
        C=args.C
    )
    
    # Save artifacts
    logger.info("\nSaving training artifacts...")
    train_module.save_training_artifacts(
        svm, scaler, codebook, metrics, splits,
        output_dir=output_dir
    )
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE")
    logger.info("="*60)
    logger.info(f"Test Accuracy: {metrics['test']['accuracy']:.4f}")
    logger.info(f"Test Precision: {metrics['test']['precision']:.4f}")
    logger.info(f"Test Recall: {metrics['test']['recall']:.4f}")
    logger.info(f"Test F1: {metrics['test']['f1']:.4f}")
    logger.info(f"\nModels saved to: {output_dir}/")


def cmd_eval(args):
    """Execute eval command."""
    logger = logging.getLogger(__name__)
    logger.info("="*60)
    logger.info("EVALUATING MODEL")
    logger.info("="*60)
    
    models_dir = Path(args.models_dir)
    
    # Load models
    logger.info(f"Loading models from {models_dir}...")
    models = infer.load_inference_models(models_dir)
    
    # Load test split
    splits_path = models_dir / "splits.json"
    splits = utils.load_config(splits_path)
    
    X_test = features.encode_bovw(splits['test']['rois'], models['codebook'])
    y_test = np.array(splits['test']['labels'])
    
    # Evaluate
    logger.info("Running evaluation...")
    metrics = train_module.evaluate_model(
        models['svm'], models['scaler'],
        X_test, y_test
    )
    
    # Print metrics
    logger.info("\n" + "="*60)
    logger.info("TEST SET METRICS")
    logger.info("="*60)
    logger.info(f"Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f}")
    logger.info(f"Recall:    {metrics['recall']:.4f}")
    logger.info(f"F1 Score:  {metrics['f1']:.4f}")
    logger.info(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    # Save report
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        utils.save_config(metrics, report_path)
        logger.info(f"\nMetrics saved to {report_path}")
    
    # Plot PR curve
    if args.pr_curve:
        pr_path = Path(args.pr_curve)
        pr_path.parent.mkdir(parents=True, exist_ok=True)
        train_module.plot_pr_curve(y_test, metrics['decision_scores'], pr_path)
        logger.info(f"PR curve saved to {pr_path}")
    
    # Plot confusion matrix
    if args.conf_matrix:
        cm_path = Path(args.conf_matrix)
        cm_path.parent.mkdir(parents=True, exist_ok=True)
        train_module.plot_confusion_matrix(metrics['confusion_matrix'], cm_path)
        logger.info(f"Confusion matrix saved to {cm_path}")


def cmd_infer(args):
    """Execute infer command."""
    logger = logging.getLogger(__name__)
    logger.info("Running inference on image...")
    
    # Load models
    models_dir = Path(args.models_dir)
    models = infer.load_inference_models(models_dir)
    
    # Load glasses overlay
    glasses_path = Path(args.glasses)
    if not glasses_path.exists():
        logger.error(f"Glasses file not found: {glasses_path}")
        return
    
    overlay = GlassesOverlay(glasses_path, scale_factor=args.scale_factor)
    
    # Load image
    image = cv2.imread(args.image)
    if image is None:
        logger.error(f"Failed to load image: {args.image}")
        return
    
    logger.info(f"Image loaded: {image.shape}")
    
    # Detect faces
    detections = infer.detect_faces(
        image, models,
        conf_threshold=args.conf,
        nms_threshold=args.nms
    )
    
    logger.info(f"Detected {len(detections)} face(s)")
    
    # Apply glasses overlay
    result = image.copy()
    for det in detections:
        x, y, w, h = det['box']
        score = det['score']
        
        # Apply glasses
        result = overlay.apply(result, (x, y, w, h))
        
        # Draw box if requested
        if not args.no_boxes:
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f"Face: {score:.2f}"
            cv2.putText(result, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Save result
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), result)
    logger.info(f"Result saved to {out_path}")


def cmd_webcam(args):
    """Execute webcam command."""
    logger = logging.getLogger(__name__)
    logger.info("="*60)
    logger.info("REAL-TIME GLASSES TRY-ON")
    logger.info("="*60)
    
    # Load models
    models_dir = Path(args.models_dir)
    logger.info(f"Loading models from {models_dir}...")
    models = infer.load_inference_models(models_dir)
    
    # Load glasses overlay
    glasses_path = Path(args.glasses)
    if not glasses_path.exists():
        logger.error(f"Glasses file not found: {glasses_path}")
        return
    
    overlay = GlassesOverlay(glasses_path, scale_factor=args.scale_factor)
    logger.info(f"Loaded glasses: {glasses_path}")
    
    # Open webcam
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        logger.error(f"Failed to open camera {args.camera}")
        return
    
    logger.info(f"Opened camera {args.camera}")
    logger.info("\nControls:")
    logger.info("  - Press 'q' to quit")
    logger.info("  - Press 'b' to toggle face boxes")
    logger.info("  - Press 'f' to toggle FPS display")
    logger.info("  - Press 's' to save screenshot")
    
    show_boxes = args.show_boxes
    show_fps = args.show_fps
    frame_count = 0
    fps = 0
    
    import time
    fps_start = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read frame")
                break
            
            frame_count += 1
            
            # Detect faces
            detections = infer.detect_faces(
                frame, models,
                conf_threshold=args.conf,
                nms_threshold=args.nms
            )
            
            # Apply glasses
            result = frame.copy()
            for det in detections:
                x, y, w, h = det['box']
                score = det['score']
                
                # Overlay glasses
                result = overlay.apply(result, (x, y, w, h))
                
                # Draw box if enabled
                if show_boxes:
                    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    label = f"Face: {score:.2f}"
                    cv2.putText(result, label, (x, y - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Compute FPS
            if frame_count % 30 == 0:
                fps_end = time.time()
                fps = 30 / (fps_end - fps_start)
                fps_start = fps_end
            
            # Draw FPS
            if show_fps:
                cv2.putText(result, f"FPS: {fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow("Glasses Try-On (Press 'q' to quit)", result)
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('b'):
                show_boxes = not show_boxes
                logger.info(f"Face boxes: {'ON' if show_boxes else 'OFF'}")
            elif key == ord('f'):
                show_fps = not show_fps
                logger.info(f"FPS display: {'ON' if show_fps else 'OFF'}")
            elif key == ord('s'):
                screenshot_path = f"screenshot_{frame_count}.jpg"
                cv2.imwrite(screenshot_path, result)
                logger.info(f"Screenshot saved: {screenshot_path}")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Webcam closed")


def cmd_create_glasses(args):
    """Execute create-glasses command."""
    logger = logging.getLogger(__name__)
    logger.info(f"Creating {args.style} glasses...")
    
    out_path = Path(args.out)
    create_sample_glasses(
        out_path,
        width=args.width,
        height=args.height,
        style=args.style
    )
    
    logger.info(f"Glasses created: {out_path}")


def main():
    """Main entry point."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Parse arguments
    parser = setup_argparse()
    args = parser.parse_args()
    
    if args.command is None:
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
    elif args.command == 'create-glasses':
        cmd_create_glasses(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
