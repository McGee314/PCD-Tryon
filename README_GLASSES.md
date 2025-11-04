# 👓 Glasses Virtual Try-On System

**Real-time glasses/sunglasses try-on menggunakan Classical Computer Vision**

Sistem ini menggunakan **SVM (Support Vector Machine) + ORB (Oriented FAST and Rotated BRIEF)** features untuk deteksi wajah, kemudian overlay kacamata dengan deteksi mata presisi.

---

## 🎯 Fitur Utama

✅ **Classical CV** - No deep learning, pure computer vision
✅ **Real-time Performance** - ≥15 FPS pada 720p webcam  
✅ **Eye-based Positioning** - Kacamata aligned sempurna dengan mata  
✅ **Auto Rotation** - Mengikuti kemiringan wajah  
✅ **Multiple Styles** - Support classic, sunglasses, aviator  
✅ **Easy to Use** - CLI sederhana untuk training & inference  

---

## 📊 Dataset Requirements

### Struktur Folder
```
data/
├── faces/          # 1000+ gambar wajah (positif)
│   ├── 001.jpg
│   ├── 002.jpg
│   └── ...
└── non_faces/      # 2000+ gambar non-wajah (negatif)
    ├── 001.jpg
    ├── 002.jpg
    ├── ANIMALS/    # Bisa pakai subfolder
    └── ...
```

### Dataset Anda
- ✅ **Faces**: 1,336 images (sudah terdeteksi)
- ✅ **Non-faces**: 2,000+ images termasuk ANIMALS folder

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Haar Cascades
```bash
python setup.py
```

### 3. Buat Sample Kacamata
```bash
# Classic glasses
python glasses_tryon_app.py create-glasses --style classic --out assets/glasses.png

# Sunglasses (gelap)
python glasses_tryon_app.py create-glasses --style sunglasses --out assets/sunglasses.png

# Aviator style
python glasses_tryon_app.py create-glasses --style aviator --out assets/aviator.png
```

### 4. Training Model
```bash
python glasses_tryon_app.py train \
    --pos_dir data/faces \
    --neg_dir data/non_faces \
    --k 256 \
    --svm linear
```

**Output**:
- `models/svm.pkl` - Trained SVM classifier
- `models/codebook.pkl` - BoVW codebook (256 visual words)
- `models/scaler.pkl` - StandardScaler
- `models/metrics.json` - Training metrics
- `models/splits.json` - Train/val/test splits

### 5. Evaluate Model
```bash
python glasses_tryon_app.py eval \
    --report results/metrics.json \
    --pr_curve results/pr_curve.png \
    --conf_matrix results/confusion_matrix.png
```

### 6. Try-On Webcam (Real-time)
```bash
python glasses_tryon_app.py webcam \
    --camera 0 \
    --glasses assets/sunglasses.png \
    --show_fps
```

**Kontrol Keyboard**:
- `q` - Quit
- `b` - Toggle face detection boxes
- `f` - Toggle FPS display
- `s` - Save screenshot

### 7. Single Image Inference
```bash
python glasses_tryon_app.py infer \
    --image test.jpg \
    --glasses assets/glasses.png \
    --out result.jpg
```

---

## 🏗️ Arsitektur Sistem

### 1. Face Detection Pipeline

```
Input Image
    ↓
[Haar Cascade ROI Proposal]  ← cv2.CascadeClassifier
    ↓
[ORB Feature Extraction]     ← cv2.ORB_create(nfeatures=500)
    ↓
[BoVW Encoding]              ← k-means codebook (k=256)
    ↓
[SVM Classification]         ← LinearSVC or RBF SVC
    ↓
[Non-Maximum Suppression]    ← IoU threshold = 0.3
    ↓
Detected Faces
```

### 2. Glasses Overlay Pipeline

```
Detected Face Box (x, y, w, h)
    ↓
[Eye Detection]              ← Haar Cascade (haarcascade_eye.xml)
    ↓
Left Eye Center + Right Eye Center
    ↓
[Compute Inter-Eye Distance] → Glasses Width = 2.5 × eye_distance
    ↓
[Compute Eye Angle]          → Rotation angle = arctan2(dy, dx)
    ↓
[Resize & Rotate Glasses]    ← cv2.resize + cv2.warpAffine
    ↓
[Position Bridge at Nose]    ← Center between eyes, 40% from top
    ↓
[Alpha Blending]             ← α·glasses + (1-α)·background
    ↓
Result Image
```

---

## 🔧 Technical Details

### ORB (Oriented FAST and Rotated BRIEF)
- **Keypoint Detection**: FAST (Features from Accelerated Segment Test)
- **Descriptor**: BRIEF (Binary Robust Independent Elementary Features) with rotation invariance
- **Config**: `nfeatures=500`, grayscale 128×128 ROI
- **Output**: 32-byte binary descriptor per keypoint

### Bag of Visual Words (BoVW)
1. Extract ORB descriptors from all training images
2. Cluster descriptors dengan **k-means** (k=256 visual words)
3. Encode setiap image: assign descriptors ke nearest centroid
4. Build histogram (256 bins), L1-normalized
5. Result: Fixed-length feature vector untuk SVM

### Support Vector Machine (SVM)
- **Linear SVM**: Fast inference, hyperplane separator
- **RBF SVM**: Non-linear boundary, Gaussian kernel
- **Hyperparameters**: C ∈ {0.1, 1.0, 10.0, 100.0}, 5-fold CV
- **Output**: Decision score untuk NMS ranking

### Eye Detection & Alignment
- **Haar Cascade**: `haarcascade_eye.xml` dari OpenCV
- **Search Region**: Upper 60% of face ROI (mata biasanya di atas)
- **Eye Centers**: (x + w/2, y + h/2) untuk left & right
- **Rotation Angle**: θ = arctan2(right_y - left_y, right_x - left_x)

### Glasses Positioning
- **Width**: 2.5 × inter-eye distance (adjustable via `--scale_factor`)
- **Horizontal**: Centered between eyes
- **Vertical**: Bridge positioned at 40% from top of glasses image
- **Rotation**: Aligned with eye angle

---

## 📈 Performance Metrics

### Target Performance
- **Face Detection AP**: ≥0.85
- **Precision**: ≥0.90
- **Recall**: ≥0.85
- **Real-time FPS**: ≥15 FPS @ 720p

### Actual Results (After Training)
```bash
python glasses_tryon_app.py eval --report results/metrics.json
```

Lihat `results/metrics.json` untuk:
- Accuracy, Precision, Recall, F1
- ROC-AUC score
- Confusion matrix
- Precision-Recall curve

---

## 🎨 Custom Glasses

### Gunakan Gambar Kacamata Sendiri
1. **Format**: PNG with alpha channel (transparency)
2. **Rekomendasi Size**: 400×120 pixels
3. **Style**: Horizontal frame dengan temple arms

**Contoh Load Custom Glasses**:
```bash
python glasses_tryon_app.py webcam \
    --camera 0 \
    --glasses path/to/your/glasses.png \
    --scale_factor 2.5
```

### Generate Programmatic Glasses
```bash
# Sunglasses gelap
python glasses_tryon_app.py create-glasses \
    --style sunglasses \
    --width 400 \
    --height 120 \
    --out assets/my_sunglasses.png
```

---

## 📂 Project Structure

```
tryon-PCD/
├── glasses_tryon_app.py          # Main CLI application
├── requirements.txt              # Python dependencies
├── setup.py                      # Setup script for cascades
│
├── svm_orb_hat/
│   └── pipelines/
│       ├── __init__.py
│       ├── utils.py              # NMS, logging, visualization
│       ├── dataset.py            # Data loading, ROI proposal
│       ├── features.py           # ORB + BoVW encoding
│       ├── train.py              # SVM training
│       ├── infer.py              # Face detection inference
│       └── glasses_overlay.py    # NEW: Glasses overlay system
│
├── data/
│   ├── faces/                    # Positive samples (1,336 images)
│   └── non_faces/                # Negative samples (2,000+ images)
│
├── assets/
│   ├── glasses.png               # Generated glasses
│   ├── sunglasses.png
│   ├── aviator.png
│   └── cascades/
│       ├── haarcascade_frontalface_default.xml
│       └── haarcascade_eye.xml
│
├── models/
│   ├── svm.pkl                   # Trained SVM
│   ├── codebook.pkl              # BoVW codebook
│   ├── scaler.pkl                # StandardScaler
│   ├── metrics.json              # Training metrics
│   └── splits.json               # Dataset splits
│
└── results/
    ├── metrics.json              # Evaluation results
    ├── pr_curve.png              # Precision-Recall curve
    └── confusion_matrix.png      # Confusion matrix
```

---

## 🐛 Troubleshooting

### Error: "Failed to load eye cascade"
```bash
# Re-run setup
python setup.py

# Or manual download
wget https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye.xml -O assets/cascades/haarcascade_eye.xml
```

### Error: "Glasses file not found"
```bash
# Generate sample glasses first
python glasses_tryon_app.py create-glasses --style sunglasses --out assets/sunglasses.png
```

### Low FPS on Webcam
```bash
# Reduce codebook size (faster encoding)
python glasses_tryon_app.py train --k 128 ...

# Lower confidence threshold (fewer proposals)
python glasses_tryon_app.py webcam --conf 0.7 ...
```

### Glasses Misaligned
```bash
# Adjust scale factor (default: 2.5)
python glasses_tryon_app.py webcam --scale_factor 3.0 ...

# Or disable rotation
# (Edit glasses_overlay.py: enable_rotation=False)
```

---

## 🔄 Next Steps

### 1. Train Your Model
```bash
python glasses_tryon_app.py train \
    --pos_dir data/faces \
    --neg_dir data/non_faces
```

### 2. Test on Webcam
```bash
python glasses_tryon_app.py create-glasses --style sunglasses --out assets/sunglasses.png

python glasses_tryon_app.py webcam \
    --camera 0 \
    --glasses assets/sunglasses.png \
    --show_fps
```

### 3. Evaluate Performance
```bash
python glasses_tryon_app.py eval \
    --report results/metrics.json \
    --pr_curve results/pr_curve.png
```

---

## 📚 References

- **ORB**: Rublee et al. (2011) - "ORB: An efficient alternative to SIFT or SURF"
- **BoVW**: Csurka et al. (2004) - "Visual categorization with bags of keypoints"
- **SVM**: Cortes & Vapnik (1995) - "Support-vector networks"
- **Haar Cascade**: Viola & Jones (2001) - "Rapid object detection using a boosted cascade"

---

## 👨‍💻 Author

**PCD Tubes ETS Team**  
Semester 5 - Pengolahan Citra Digital  
Universitas: [Your University]

---

## 📄 License

MIT License - See `LICENSE` file

---

## 🎉 Demo

Setelah training selesai:

```bash
# Real-time webcam dengan sunglasses
python glasses_tryon_app.py webcam --camera 0 --glasses assets/sunglasses.png --show_fps
```

**Expected Output**:
- ✅ Face detection boxes (press 'b' to toggle)
- ✅ Glasses overlay aligned dengan mata
- ✅ Rotation mengikuti kemiringan wajah
- ✅ FPS counter (target: ≥15 FPS)

---

**Selamat Mencoba! 🚀**
