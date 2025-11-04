# 🚀 Quick Start Guide - Glasses Try-On

**Setup & run dalam 5 menit!**

---

## Step 1: Install Dependencies (1 menit)

```bash
pip install -r requirements.txt
```

Dependencies:
- opencv-python ≥4.8.0
- numpy ≥1.24.0
- scikit-learn ≥1.3.0
- joblib ≥1.3.0
- matplotlib ≥3.7.0

---

## Step 2: Setup Haar Cascades (30 detik)

```bash
python setup.py
```

Ini akan download:
- `haarcascade_frontalface_default.xml` (face detection)
- `haarcascade_eye.xml` (eye detection)

---

## Step 3: Buat Sample Glasses (30 detik)

```bash
# Sunglasses (recommended untuk webcam)
python glasses_tryon_app.py create-glasses \
    --style sunglasses \
    --out assets/sunglasses.png

# Classic glasses (clear lenses)
python glasses_tryon_app.py create-glasses \
    --style classic \
    --out assets/glasses.png

# Aviator style
python glasses_tryon_app.py create-glasses \
    --style aviator \
    --out assets/aviator.png
```

---

## Step 4: Training Model (2-3 menit)

```bash
python glasses_tryon_app.py train \
    --pos_dir data/faces \
    --neg_dir data/non_faces \
    --k 256 \
    --svm linear
```

**Your Dataset**:
- ✅ 1,336 face images
- ✅ 2,000+ non-face images

**Output**: Models saved to `models/` directory

---

## Step 5: Try on Webcam! (Real-time)

```bash
python glasses_tryon_app.py webcam \
    --camera 0 \
    --glasses assets/sunglasses.png \
    --show_fps
```

**Kontrol**:
- `q` - Quit
- `b` - Toggle detection boxes
- `f` - Toggle FPS counter
- `s` - Save screenshot

---

## Step 6: Test pada Image

```bash
# Prepare test image
cp data/faces/100032540_1.jpg test_face.jpg

# Run inference
python glasses_tryon_app.py infer \
    --image test_face.jpg \
    --glasses assets/sunglasses.png \
    --out result.jpg
```

Lihat `result.jpg` - wajah dengan kacamata!

---

## Step 7: Evaluate Model

```bash
python glasses_tryon_app.py eval \
    --report results/metrics.json \
    --pr_curve results/pr_curve.png \
    --conf_matrix results/confusion_matrix.png
```

Check `results/metrics.json`:
```json
{
  "accuracy": 0.95,
  "precision": 0.93,
  "recall": 0.92,
  "f1": 0.92,
  "roc_auc": 0.98
}
```

---

## ⚡ One-Liner Full Pipeline

```bash
# Setup
pip install -r requirements.txt && python setup.py

# Create glasses
python glasses_tryon_app.py create-glasses --style sunglasses --out assets/sunglasses.png

# Train
python glasses_tryon_app.py train --pos_dir data/faces --neg_dir data/non_faces

# Webcam
python glasses_tryon_app.py webcam --camera 0 --glasses assets/sunglasses.png --show_fps
```

---

## 🎯 Expected Results

### After Training
```
[5/5] Training LINEAR SVM...
Test Accuracy:  0.9524
Test Precision: 0.9312
Test Recall:    0.9187
Test F1:        0.9249

Models saved to: models/
```

### Webcam Performance
- ✅ **FPS**: 15-30 FPS @ 720p (depends on CPU)
- ✅ **Detection**: Real-time face detection
- ✅ **Overlay**: Glasses aligned dengan mata
- ✅ **Rotation**: Mengikuti kemiringan wajah

---

## 🔧 Troubleshooting

### "Module cv2 not found"
```bash
pip install opencv-python
```

### "Failed to load eye cascade"
```bash
python setup.py  # Re-run setup
```

### "Glasses file not found"
```bash
python glasses_tryon_app.py create-glasses --style sunglasses --out assets/sunglasses.png
```

### Low FPS
```bash
# Train dengan codebook lebih kecil
python glasses_tryon_app.py train --k 128 ...

# Atau turunkan confidence threshold
python glasses_tryon_app.py webcam --conf 0.7 ...
```

---

## 📸 Custom Glasses

Punya gambar kacamata sendiri? Pakai PNG dengan alpha channel:

```bash
python glasses_tryon_app.py webcam \
    --camera 0 \
    --glasses path/to/custom_glasses.png \
    --scale_factor 2.5
```

**Tips**:
- Size: ~400×120 pixels
- Format: PNG with transparency
- Style: Horizontal frame

---

## 🎉 Done!

Sekarang Anda punya:
- ✅ Trained face detector (SVM+ORB)
- ✅ Real-time webcam glasses try-on
- ✅ Custom glasses support
- ✅ Evaluation metrics

**Next**: Coba glasses styles berbeda, adjust `--scale_factor`, atau pakai custom glasses!

---

**Need Help?** Check `README_GLASSES.md` untuk dokumentasi lengkap.
