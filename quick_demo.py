#!/usr/bin/env python3
"""
Quick Demo - Glasses Overlay Tanpa Training

Demo sederhana untuk test glasses overlay pada image tanpa perlu training model.
Menggunakan Haar Cascade langsung untuk deteksi wajah.
"""

import sys
import cv2
import numpy as np
from pathlib import Path

# Add to path
sys.path.insert(0, str(Path(__file__).parent))

from svm_orb_hat.pipelines.glasses_overlay import GlassesOverlay, create_sample_glasses

print("=" * 60)
print("👓 QUICK DEMO - GLASSES OVERLAY")
print("=" * 60)

# 1. Generate sample glasses
print("\n[1/5] Generating sample glasses...")
assets_dir = Path("assets")
assets_dir.mkdir(exist_ok=True)

glasses_path = assets_dir / "sunglasses.png"
if not glasses_path.exists():
    create_sample_glasses(glasses_path, style="sunglasses")
    print(f"✓ Created: {glasses_path}")
else:
    print(f"✓ Using existing: {glasses_path}")

# 2. Initialize glasses overlay
print("\n[2/5] Initializing glasses overlay...")
try:
    overlay = GlassesOverlay(glasses_path, scale_factor=2.5)
    print("✓ Glasses overlay ready")
except Exception as e:
    print(f"✗ Error: {e}")
    sys.exit(1)

# 3. Initialize face detector (Haar Cascade)
print("\n[3/5] Loading face detector...")
cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(cascade_path)
if face_cascade.empty():
    print(f"✗ Failed to load cascade from {cascade_path}")
    sys.exit(1)
print("✓ Face detector loaded")

# 4. Load test image or use webcam
print("\n[4/5] Image source...")
print("Choose mode:")
print("  1 - Use webcam (real-time)")
print("  2 - Use test image from data/faces/")

try:
    choice = input("Enter choice (1 or 2): ").strip()
except KeyboardInterrupt:
    print("\n\nDemo cancelled")
    sys.exit(0)

if choice == "1":
    # Webcam mode
    print("\n[5/5] Starting webcam...")
    print("\nControls:")
    print("  - Press 'q' to quit")
    print("  - Press 's' to save screenshot")
    print("  - Press 'b' to toggle face boxes")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("✗ Failed to open webcam")
        sys.exit(1)
    
    show_boxes = False
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("✗ Failed to read frame")
                break
            
            frame_count += 1
            
            # Detect faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            # Apply glasses on each face
            result = frame.copy()
            for (x, y, w, h) in faces:
                try:
                    result = overlay.apply(result, (x, y, w, h))
                    
                    # Draw box if enabled
                    if show_boxes:
                        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(result, "Face", (x, y - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                except Exception as e:
                    print(f"Warning: Failed to apply glasses: {e}")
            
            # Show FPS
            if frame_count > 0 and frame_count % 30 == 0:
                cv2.putText(result, f"Frames: {frame_count}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            
            cv2.imshow("Glasses Try-On Demo (Press 'q' to quit)", result)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('b'):
                show_boxes = not show_boxes
                print(f"Face boxes: {'ON' if show_boxes else 'OFF'}")
            elif key == ord('s'):
                screenshot_path = f"screenshot_{frame_count}.jpg"
                cv2.imwrite(screenshot_path, result)
                print(f"Screenshot saved: {screenshot_path}")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\nProcessed {frame_count} frames")
        print("✓ Demo complete!")

elif choice == "2":
    # Image mode
    print("\n[5/5] Processing test image...")
    
    # Find first image in data/faces/
    faces_dir = Path("data/faces")
    if not faces_dir.exists():
        print(f"✗ Directory not found: {faces_dir}")
        sys.exit(1)
    
    test_images = list(faces_dir.glob("*.jpg")) + list(faces_dir.glob("*.jpeg")) + list(faces_dir.glob("*.png"))
    if not test_images:
        print(f"✗ No images found in {faces_dir}")
        sys.exit(1)
    
    test_image_path = test_images[0]
    print(f"Using: {test_image_path.name}")
    
    # Load image
    image = cv2.imread(str(test_image_path))
    if image is None:
        print(f"✗ Failed to load {test_image_path}")
        sys.exit(1)
    
    print(f"Image size: {image.shape}")
    
    # Detect faces
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )
    
    print(f"Detected {len(faces)} face(s)")
    
    # Apply glasses
    result = image.copy()
    for i, (x, y, w, h) in enumerate(faces):
        print(f"  Face {i+1}: ({x}, {y}, {w}, {h})")
        try:
            result = overlay.apply(result, (x, y, w, h))
            
            # Draw box
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(result, f"Face {i+1}", (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        except Exception as e:
            print(f"  Warning: Failed to apply glasses on face {i+1}: {e}")
    
    # Save result
    output_path = "result_with_glasses.jpg"
    cv2.imwrite(output_path, result)
    print(f"\n✓ Result saved: {output_path}")
    
    # Show result
    print("\nDisplaying result (press any key to close)...")
    cv2.imshow("Result - Press any key to close", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print("✓ Demo complete!")

else:
    print("Invalid choice")
    sys.exit(1)

print("\n" + "=" * 60)
print("Demo finished successfully!")
print("=" * 60)
