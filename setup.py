#!/usr/bin/env python3
"""
Quick setup script for SVM+ORB Face Detector
Creates sample assets, downloads cascades, and prepares environment.
"""

import cv2
import numpy as np
from pathlib import Path
import sys


def create_sample_hat(output_path: Path):
    """Create a simple sample hat image."""
    w, h = 400, 300
    hat = np.zeros((h, w, 4), dtype=np.uint8)
    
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
    
    # Highlights
    cv2.rectangle(hat, (crown_left, crown_top), (crown_left + 20, crown_bottom), 
                 (80, 80, 80, 255), -1)
    cv2.rectangle(hat, (0, brim_top), (w, brim_top + 10), 
                 (80, 80, 80, 255), -1)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), hat)
    print(f"✓ Created sample hat at {output_path}")


def verify_cascades():
    """Verify Haar cascade files are available."""
    face_cascade = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    eye_cascade = cv2.data.haarcascades + 'haarcascade_eye.xml'
    
    if Path(face_cascade).exists():
        print(f"✓ Face cascade found: {face_cascade}")
    else:
        print(f"✗ Face cascade not found!")
        return False
    
    if Path(eye_cascade).exists():
        print(f"✓ Eye cascade found: {eye_cascade}")
    else:
        print(f"✗ Eye cascade not found!")
        return False
    
    return True


def create_directory_structure():
    """Create required directories."""
    dirs = [
        'svm_orb_hat/models',
        'svm_orb_hat/assets',
        'svm_orb_hat/assets/cascades',
        'data/faces',
        'data/non_faces',
        'reports'
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {dir_path}")


def create_sample_data():
    """Create some simple sample images for testing (if no data exists)."""
    faces_dir = Path('data/faces')
    non_faces_dir = Path('data/non_faces')
    
    # Check if directories have content
    if list(faces_dir.glob('*.jpg')) or list(faces_dir.glob('*.png')):
        print(f"✓ Face samples already exist in {faces_dir}")
    else:
        print(f"⚠ No face samples found in {faces_dir}")
        print("  Please add face images to data/faces/ before training")
    
    if list(non_faces_dir.glob('*.jpg')) or list(non_faces_dir.glob('*.png')):
        print(f"✓ Non-face samples already exist in {non_faces_dir}")
    else:
        print(f"⚠ No non-face samples found in {non_faces_dir}")
        print("  Please add non-face images to data/non_faces/ before training")


def main():
    print("=" * 60)
    print("SVM+ORB Face Detector - Setup Script")
    print("=" * 60)
    print()
    
    # Create directory structure
    print("[1/4] Creating directory structure...")
    create_directory_structure()
    print()
    
    # Create sample hat
    print("[2/4] Creating sample hat asset...")
    try:
        create_sample_hat(Path('svm_orb_hat/assets/hat.png'))
    except Exception as e:
        print(f"✗ Failed to create hat: {e}")
    print()
    
    # Verify cascades
    print("[3/4] Verifying Haar cascades...")
    if verify_cascades():
        print("✓ All cascades available")
    else:
        print("✗ Some cascades missing. Please check OpenCV installation.")
    print()
    
    # Check sample data
    print("[4/4] Checking sample data...")
    create_sample_data()
    print()
    
    print("=" * 60)
    print("Setup Complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("1. Add face images to data/faces/")
    print("2. Add non-face images to data/non_faces/")
    print("3. Train the model:")
    print("   cd svm_orb_hat")
    print("   python app.py train --pos_dir ../data/faces --neg_dir ../data/non_faces")
    print()
    print("For more information, see README.md")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nError during setup: {e}")
        sys.exit(1)
