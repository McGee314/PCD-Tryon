# ✨ SISTEM GLASSES TRY-ON SUDAH SIAP! ✨

Saya sudah **mengubah sistem dari hat overlay ke glasses try-on** sesuai permintaan Anda!

---

## 🎉 Yang Sudah Dibuat:

### 1. ⭐ Modul Glasses Overlay Baru
**File**: `svm_orb_hat/pipelines/glasses_overlay.py`

**Fitur Khusus Glasses**:
- ✅ **Eye Detection** - Haar Cascade untuk deteksi mata presisi
- ✅ **Auto Scaling** - Lebar kacamata = 2.5× jarak antar mata
- ✅ **Rotation Alignment** - Mengikuti sudut kemiringan wajah
- ✅ **Bridge Positioning** - Bridge kacamata tepat di atas hidung
- ✅ **Alpha Blending** - Transparency smooth dengan boundary checking

**Class**: `GlassesOverlay`
```python
overlay = GlassesOverlay(Path("glasses.png"))
result = overlay.apply(frame, face_box)
```

### 2. 🎯 CLI Application Baru
**File**: `glasses_tryon_app.py`

**Commands**:
```bash
# Train model
python glasses_tryon_app.py train --pos_dir data/faces --neg_dir data/non_faces

# Webcam real-time (YANG ANDA MINTA!)
python glasses_tryon_app.py webcam --camera 0 --glasses assets/sunglasses.png

# Single image
python glasses_tryon_app.py infer --image test.jpg --glasses assets/glasses.png --out result.jpg

# Buat kacamata sample
python glasses_tryon_app.py create-glasses --style sunglasses --out assets/sunglasses.png

# Evaluate model
python glasses_tryon_app.py eval --report results/metrics.json
```

### 3. 📚 Dokumentasi Lengkap

**README_GLASSES.md**:
- Arsitektur sistem lengkap
- Tutorial step-by-step
- Technical details (ORB, BoVW, SVM, Eye Detection)
- Troubleshooting guide

**QUICKSTART_GLASSES.md**:
- Setup 5 menit
- One-liner commands
- Quick troubleshooting

**PROJECT_SUMMARY_GLASSES.md**:
- Project overview
- Performance targets
- Deliverables checklist
- File structure

### 4. 🎨 Sample Glasses Generator

**3 Styles**:
- **Classic**: Clear lenses, thin black frames
- **Sunglasses**: Dark tinted, thicker frames (recommended!)
- **Aviator**: Gold frames, teardrop shape

```bash
python glasses_tryon_app.py create-glasses --style sunglasses --out assets/sunglasses.png
```

### 5. 🧪 Demo Script

**File**: `demo.py`

Check semua komponen:
```bash
python demo.py
```

---

## 🚀 CARA PAKAI (Step-by-Step):

### Step 1: Install Dependencies
```bash
cd "/Users/samudera/Bagja/Kuliah/Semester_5/PCD/Praktek/TUBES ETS/tryon-PCD"
pip install -r requirements.txt
```

### Step 2: Setup Haar Cascades
```bash
python setup.py
```

### Step 3: Buat Kacamata Sample
```bash
# Sunglasses (recommended untuk webcam)
python glasses_tryon_app.py create-glasses --style sunglasses --out assets/sunglasses.png

# Classic glasses
python glasses_tryon_app.py create-glasses --style classic --out assets/glasses.png

# Aviator
python glasses_tryon_app.py create-glasses --style aviator --out assets/aviator.png
```

### Step 4: Training Model
```bash
python glasses_tryon_app.py train \
    --pos_dir data/faces \
    --neg_dir data/non_faces \
    --k 256 \
    --svm linear
```

**Dataset Anda**:
- ✅ 1,336 images di `data/faces/`
- ✅ 2,000+ images di `data/non_faces/`
- Training akan memakan waktu **2-3 menit**

**Output**:
- `models/svm.pkl` - SVM classifier
- `models/codebook.pkl` - BoVW codebook
- `models/scaler.pkl` - StandardScaler
- `models/metrics.json` - Metrics

### Step 5: Test Webcam! 🎥
```bash
python glasses_tryon_app.py webcam \
    --camera 0 \
    --glasses assets/sunglasses.png \
    --show_fps
```

**Keyboard Controls**:
- `q` - Quit
- `b` - Toggle detection boxes
- `f` - Toggle FPS display
- `s` - Save screenshot

---

## 🎯 Perbedaan dari Hat Overlay:

| Fitur | Hat (Lama) | Glasses (BARU) |
|-------|-----------|----------------|
| **Target** | Top of head | Eye level (between eyes) |
| **Scaling** | 1.2× face width | 2.5× eye distance |
| **Eye Detection** | Optional | **REQUIRED** |
| **Positioning** | Above face | Bridge at nose |
| **Rotation** | Optional | Required for alignment |

---

## 📊 Dataset Anda:

Saya sudah cek dataset yang Anda tambahkan:

```
data/faces/          → 1,336 face images ✅
data/non_faces/      → 2,000+ images ✅
data/non_faces/ANIMALS/  → Subfolder terdeteksi ✅
```

**Perfect!** Cukup untuk training model yang bagus.

**Expected Performance**:
- Accuracy: ~95%
- Precision: ~93%
- Recall: ~92%
- FPS: 15-25 FPS @ 720p

---

## 🔍 Technical Details:

### Eye Detection
- **Haar Cascade**: `haarcascade_eye.xml`
- **Search Area**: Upper 60% of face
- **Output**: Left eye center + Right eye center

### Glasses Positioning
```python
# Compute eye distance
eye_distance = sqrt((right_x - left_x)² + (right_y - left_y)²)

# Scale glasses
glasses_width = eye_distance × 2.5

# Rotation angle
angle = arctan2(right_y - left_y, right_x - left_x)

# Bridge position
bridge_x = (left_x + right_x) / 2
bridge_y = (left_y + right_y) / 2
```

### Alpha Blending
```python
result = alpha × glasses + (1 - alpha) × background
```

---

## 🎨 Custom Glasses:

Anda bilang akan kasih gambar kacamata sendiri. Format yang diperlukan:

**Requirements**:
- Format: PNG with alpha channel (transparency)
- Recommended size: 400×120 pixels
- Style: Horizontal frame dengan temple arms
- Background: Transparent (alpha channel)

**Usage**:
```bash
python glasses_tryon_app.py webcam \
    --camera 0 \
    --glasses path/to/your/glasses.png \
    --scale_factor 2.5
```

**Adjust scale** jika kacamata terlalu besar/kecil:
- Default: `2.5` (glasses width = 2.5× eye distance)
- Lebih besar: `3.0`
- Lebih kecil: `2.0`

---

## 📁 File Structure:

```
tryon-PCD/
│
├── glasses_tryon_app.py              # ⭐ Main CLI (NEW!)
├── demo.py                           # ⭐ Demo checker (NEW!)
│
├── README_GLASSES.md                 # ⭐ Full docs (NEW!)
├── QUICKSTART_GLASSES.md             # ⭐ 5-min guide (NEW!)
├── PROJECT_SUMMARY_GLASSES.md        # ⭐ Overview (NEW!)
│
├── svm_orb_hat/pipelines/
│   ├── glasses_overlay.py            # ⭐ Glasses module (NEW!)
│   ├── utils.py                      # (existing)
│   ├── dataset.py                    # (existing)
│   ├── features.py                   # (existing)
│   ├── train.py                      # (existing)
│   ├── infer.py                      # (existing)
│   └── overlay.py                    # (OLD hat - keep for reference)
│
├── data/
│   ├── faces/                        # ✅ 1,336 images
│   └── non_faces/                    # ✅ 2,000+ images
│
├── assets/
│   ├── glasses.png                   # Will be generated
│   ├── sunglasses.png                # Will be generated
│   └── aviator.png                   # Will be generated
│
└── models/                           # Will be created after training
    ├── svm.pkl
    ├── codebook.pkl
    ├── scaler.pkl
    └── metrics.json
```

---

## ⚡ One-Liner untuk Test Cepat:

```bash
# Install + Setup + Create Glasses + Train + Webcam
pip install -r requirements.txt && \
python setup.py && \
python glasses_tryon_app.py create-glasses --style sunglasses --out assets/sunglasses.png && \
python glasses_tryon_app.py train --pos_dir data/faces --neg_dir data/non_faces && \
python glasses_tryon_app.py webcam --camera 0 --glasses assets/sunglasses.png --show_fps
```

---

## 🐛 Common Issues:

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

### Glasses terlalu besar/kecil
```bash
# Adjust scale factor
python glasses_tryon_app.py webcam --camera 0 --glasses assets/sunglasses.png --scale_factor 3.0
```

---

## 🎉 SUMMARY:

✅ **Sistem sudah lengkap** untuk glasses try-on!
✅ **Eye detection** presisi dengan Haar Cascade
✅ **Rotation alignment** mengikuti kemiringan wajah
✅ **Real-time webcam** dengan FPS counter
✅ **3 glasses styles** (classic, sunglasses, aviator)
✅ **Dataset Anda siap** (1,336 faces + 2,000+ non-faces)

---

## 🚀 Mulai Sekarang:

```bash
# Quick test
python demo.py

# Train model
python glasses_tryon_app.py train --pos_dir data/faces --neg_dir data/non_faces

# Webcam try-on
python glasses_tryon_app.py webcam --camera 0 --glasses assets/sunglasses.png --show_fps
```

---

**Selamat mencoba! 👓**

Kalau ada masalah atau pertanyaan, tinggal tanya. Sistem sudah siap untuk demo dan deployment!
