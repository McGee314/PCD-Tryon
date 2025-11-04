#!/usr/bin/env python3
"""
Quick Demo Script - Glasses Try-On System

Test semua komponen secara sequential:
1. Generate sample glasses
2. Verify imports
3. Show usage examples

Run: python demo.py
"""

import sys
from pathlib import Path

print("=" * 60)
print("👓 GLASSES TRY-ON SYSTEM - DEMO")
print("=" * 60)
print()

# Check Python version
print(f"[✓] Python version: {sys.version.split()[0]}")

# Check dependencies
print("\n📦 Checking dependencies...")
dependencies = {
    'cv2': 'opencv-python',
    'numpy': 'numpy',
    'sklearn': 'scikit-learn',
    'joblib': 'joblib',
    'matplotlib': 'matplotlib'
}

missing = []
for module, package in dependencies.items():
    try:
        __import__(module)
        print(f"  [✓] {package}")
    except ImportError:
        print(f"  [✗] {package} - MISSING")
        missing.append(package)

if missing:
    print(f"\n⚠️  Missing dependencies: {', '.join(missing)}")
    print("   Install with: pip install -r requirements.txt")
    sys.exit(1)

print("\n[✓] All dependencies installed!")

# Check project structure
print("\n📁 Checking project structure...")
required_dirs = [
    'svm_orb_hat/pipelines',
    'data/faces',
    'data/non_faces',
    'assets',
    'models'
]

for dir_path in required_dirs:
    path = Path(dir_path)
    if path.exists():
        if dir_path.startswith('data'):
            # Count files
            files = list(path.glob('*.jpg')) + list(path.glob('*.jpeg')) + list(path.glob('*.png'))
            print(f"  [✓] {dir_path}/ ({len(files)} images)")
        else:
            print(f"  [✓] {dir_path}/")
    else:
        print(f"  [!] {dir_path}/ - Creating...")
        path.mkdir(parents=True, exist_ok=True)

# Check key files
print("\n📄 Checking key files...")
key_files = [
    'glasses_tryon_app.py',
    'svm_orb_hat/pipelines/glasses_overlay.py',
    'svm_orb_hat/pipelines/utils.py',
    'svm_orb_hat/pipelines/dataset.py',
    'svm_orb_hat/pipelines/features.py',
    'svm_orb_hat/pipelines/train.py',
    'svm_orb_hat/pipelines/infer.py',
    'requirements.txt',
    'setup.py'
]

for file_path in key_files:
    path = Path(file_path)
    if path.exists():
        size_kb = path.stat().st_size / 1024
        print(f"  [✓] {file_path} ({size_kb:.1f} KB)")
    else:
        print(f"  [✗] {file_path} - MISSING")

# Generate sample glasses
print("\n🎨 Generating sample glasses...")
try:
    import cv2
    import numpy as np
    
    # Import our glasses generator
    sys.path.insert(0, str(Path(__file__).parent))
    from svm_orb_hat.pipelines.glasses_overlay import create_sample_glasses
    
    assets_dir = Path('assets')
    assets_dir.mkdir(exist_ok=True)
    
    styles = ['classic', 'sunglasses', 'aviator']
    for style in styles:
        output_path = assets_dir / f"{style}.png"
        if not output_path.exists():
            create_sample_glasses(output_path, style=style)
            print(f"  [✓] Created {style}.png")
        else:
            print(f"  [✓] {style}.png already exists")
    
    print("\n[✓] Sample glasses generated in assets/")

except Exception as e:
    print(f"\n[✗] Failed to generate glasses: {e}")
    print("    Run: python glasses_tryon_app.py create-glasses --style sunglasses --out assets/sunglasses.png")

# Check dataset
print("\n📊 Dataset Summary...")
faces_dir = Path('data/faces')
non_faces_dir = Path('data/non_faces')

if faces_dir.exists():
    face_images = list(faces_dir.glob('*.jpg')) + list(faces_dir.glob('*.jpeg')) + list(faces_dir.glob('*.png'))
    print(f"  Positive samples (faces): {len(face_images)}")
else:
    print("  [!] No faces directory found")

if non_faces_dir.exists():
    non_face_images = list(non_faces_dir.glob('*.jpg')) + list(non_faces_dir.glob('*.jpeg')) + list(non_faces_dir.glob('*.png'))
    # Check for subdirectories (like ANIMALS)
    subdirs = [d for d in non_faces_dir.iterdir() if d.is_dir()]
    print(f"  Negative samples (non-faces): {len(non_face_images)}")
    if subdirs:
        print(f"  Subdirectories: {[d.name for d in subdirs]}")
else:
    print("  [!] No non_faces directory found")

# Check if Haar Cascades exist
print("\n🔍 Checking Haar Cascades...")
cascade_dir = Path('assets/cascades')
if cascade_dir.exists():
    cascades = ['haarcascade_frontalface_default.xml', 'haarcascade_eye.xml']
    for cascade in cascades:
        cascade_path = cascade_dir / cascade
        if cascade_path.exists():
            print(f"  [✓] {cascade}")
        else:
            print(f"  [✗] {cascade} - Run setup.py")
else:
    print("  [!] Cascades directory not found - Run: python setup.py")

# Usage examples
print("\n" + "=" * 60)
print("🚀 NEXT STEPS")
print("=" * 60)

print("\n1. Setup (if not done):")
print("   pip install -r requirements.txt")
print("   python setup.py")

print("\n2. Train model:")
print("   python glasses_tryon_app.py train \\")
print("       --pos_dir data/faces \\")
print("       --neg_dir data/non_faces \\")
print("       --k 256 --svm linear")

print("\n3. Test on webcam:")
print("   python glasses_tryon_app.py webcam \\")
print("       --camera 0 \\")
print("       --glasses assets/sunglasses.png \\")
print("       --show_fps")

print("\n4. Single image inference:")
print("   python glasses_tryon_app.py infer \\")
print("       --image test.jpg \\")
print("       --glasses assets/glasses.png \\")
print("       --out result.jpg")

print("\n5. Evaluate model:")
print("   python glasses_tryon_app.py eval \\")
print("       --report results/metrics.json \\")
print("       --pr_curve results/pr_curve.png")

print("\n" + "=" * 60)
print("📚 DOCUMENTATION")
print("=" * 60)
print("  - README_GLASSES.md      : Comprehensive guide")
print("  - QUICKSTART_GLASSES.md  : 5-minute setup")
print("  - PROJECT_SUMMARY_GLASSES.md : Technical overview")

print("\n" + "=" * 60)
print("✅ DEMO COMPLETE")
print("=" * 60)
print("\n👓 System ready for glasses try-on!")
print("   Start with: python glasses_tryon_app.py --help")
print()
