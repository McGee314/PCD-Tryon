# SVM+ORB Face Detector with Hat Overlay

A classical computer vision pipeline for face detection using **ORB (Oriented FAST and Rotated BRIEF)** features and **SVM (Support Vector Machine)** classification, with real-time hat overlay capability.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 🎯 Overview

This project implements a **no-deep-learning** face detection system that:
- Uses **Haar Cascade** for fast face region proposals
- Extracts **ORB keypoint descriptors** from candidate regions
- Encodes features using **Bag of Visual Words (BoVW)** with k-means
- Classifies regions as face/non-face using **Linear or RBF SVM**
- Applies **Non-Maximum Suppression (NMS)** for clean detections
- Overlays a PNG hat image with alpha blending and optional eye-based rotation

**Key Features:**
- ✅ Classical CV pipeline - explainable and fast
- ✅ ~15+ FPS on 720p webcam (mid-range laptop)
- ✅ Configurable ORB features and codebook size
- ✅ Linear SVM (fast) and RBF SVM (accurate) support
- ✅ Eye-based hat rotation for natural alignment
- ✅ CLI with train, eval, infer, and webcam modes

---

## 📦 Installation

### Prerequisites
- Python 3.10 or higher
- Webcam (optional, for real-time mode)

### Setup

1. **Clone or download the project:**
```bash
cd tryon-PCD
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Create sample hat asset (if needed):**
```bash
python3 -c "from svm_orb_hat.pipelines.overlay import create_sample_hat; from pathlib import Path; create_sample_hat(Path('svm_orb_hat/assets/hat.png'))"
```

---

## 📂 Project Structure

```
tryon-PCD/
├── svm_orb_hat/
│   ├── app.py                 # Main CLI entry point
│   ├── pipelines/
│   │   ├── __init__.py
│   │   ├── dataset.py         # Dataset loading, ROI proposal, splitting
│   │   ├── features.py        # ORB extraction, BoVW encoding
│   │   ├── train.py           # SVM training, evaluation, metrics
│   │   ├── infer.py           # Inference pipeline, NMS
│   │   ├── overlay.py         # Hat overlay with alpha blending
│   │   └── utils.py           # Utilities (NMS, IoU, logging, viz)
│   ├── models/                # Trained models (generated)
│   │   ├── codebook.pkl
│   │   ├── svm.pkl
│   │   ├── scaler.pkl
│   │   └── config.json
│   ├── assets/
│   │   ├── hat.png            # Hat image with alpha channel
│   │   └── cascades/          # Haar cascades (auto-loaded from OpenCV)
│   └── notebooks/
│       └── EDA.ipynb          # Optional: exploratory data analysis
├── data/
│   ├── faces/                 # Positive face samples
│   └── non_faces/             # Negative non-face samples
├── requirements.txt
└── README.md
```

---

## 🚀 Usage

### 1. Prepare Dataset

Create two directories:
- `data/faces/` - positive face images (cropped faces or full images with faces)
- `data/non_faces/` - negative samples (images without faces)

**Tips:**
- **Positive samples:** 100-500+ face images work well. Can be cropped faces or full images.
- **Negative samples:** Background images, textures, random patches. The system can auto-generate more from face images.
- Use diverse lighting, angles, and backgrounds for better generalization.

**Quick start with existing datasets:**
- **LFW (Labeled Faces in the Wild):** http://vis-www.cs.umass.edu/lfw/
- **WIDER FACE:** http://shuoyang1213.me/WIDERFACE/
- For negatives: Use ImageNet random crops, texture databases, or random image patches.

### 2. Train the Model

```bash
cd svm_orb_hat
python app.py train \
  --pos_dir ../data/faces \
  --neg_dir ../data/non_faces \
  --k 256 \
  --max_desc 200000 \
  --svm linear \
  --n_features 500
```

**Key parameters:**
- `--k`: Number of visual words (codebook size). Typical: 128-512. Higher = more expressive but slower.
- `--max_desc`: Max descriptors for k-means training. 200k is a good default.
- `--svm`: `linear` (fast, good for high-dim BoVW) or `rbf` (more flexible, slower).
- `--n_features`: ORB keypoints per image. 500 is a good balance.
- `--C`: SVM regularization (0 = auto grid search).

**Training time:** ~1-3 minutes for 200 samples on a laptop.

**Output:**
- `models/codebook.pkl` - k-means visual vocabulary
- `models/svm.pkl` - trained SVM classifier
- `models/scaler.pkl` - feature standardization
- `models/config.json` - training configuration
- `models/test_metrics.json` - evaluation results
- `models/test_curves.png` - ROC and PR curves

### 3. Evaluate the Model

```bash
python app.py eval \
  --pos_dir ../data/faces \
  --neg_dir ../data/non_faces \
  --report reports/metrics.json \
  --pr reports/pr_curve.png
```

**Metrics computed:**
- Accuracy, Precision, Recall, F1
- ROC-AUC, Precision-Recall curve
- Confusion matrix
- Classification report

### 4. Inference on Image

```bash
python app.py infer \
  --image ../ANIMALS/cat.jpg \
  --out output.jpg \
  --hat assets/hat.png \
  --show
```

**Parameters:**
- `--hat`: Path to hat PNG (must have alpha channel)
- `--hat_scale`: Hat width relative to face (default: 1.2)
- `--hat_offset`: Vertical offset ratio (default: -0.1, above face)
- `--no_rotation`: Disable eye-based rotation
- `--conf_threshold`: Minimum SVM confidence (default: 0.0)
- `--nms_threshold`: IoU threshold for NMS (default: 0.3)

### 5. Real-time Webcam

```bash
python app.py webcam \
  --camera 0 \
  --hat assets/hat.png
```

**Controls:**
- Press `h` to toggle hat overlay on/off
- Press `q` to quit

**Expected performance:** ≥15 FPS on 720p webcam (Intel i5/M1 or better).

---

## 🧠 How It Works

### Pipeline Overview

```
Input Image
    ↓
[1] Haar Cascade ROI Proposal  →  Candidate face boxes
    ↓
[2] Extract ORB Descriptors    →  Keypoint features (per box)
    ↓
[3] BoVW Encoding              →  Histogram of visual words
    ↓
[4] SVM Classification         →  Face probability score
    ↓
[5] Non-Maximum Suppression    →  Final face boxes
    ↓
[6] Hat Overlay                →  Alpha blending + rotation
    ↓
Output Image
```

### Technical Details

#### 1. **ROI Proposal (Haar Cascade)**
- Fast pre-filter to propose face candidate regions
- Reduces search space dramatically
- Uses `haarcascade_frontalface_default.xml` from OpenCV

#### 2. **ORB Feature Extraction**
- **ORB (Oriented FAST and Rotated BRIEF):** Fast, rotation-invariant keypoint detector
- Extracts up to 500 keypoints per ROI (configurable)
- Each descriptor is a 32-byte binary vector
- Much faster than SIFT/SURF, patent-free

#### 3. **Bag of Visual Words (BoVW)**
- **Problem:** ORB descriptors are variable-length (different # of keypoints per image)
- **Solution:** Quantize descriptors into a fixed vocabulary (codebook)
- **Process:**
  1. Collect descriptors from training images
  2. Run k-means clustering (k=256 by default)
  3. Each cluster center = one "visual word"
  4. For any image: assign each descriptor to nearest word → histogram
  5. L1-normalize histogram → fixed-length feature vector
- **Result:** Variable-length descriptors → fixed-size vector (k dimensions)

#### 4. **SVM Classification**
- **Linear SVM:** Fast, works well for high-dimensional BoVW features (recommended)
- **RBF SVM:** More flexible decision boundary, slower, better for small k
- **Training:** 5-fold cross-validation with grid search for C (and gamma if RBF)
- **Output:** Decision function score (higher = more confident face)

#### 5. **Non-Maximum Suppression (NMS)**
- Removes overlapping detections
- Keeps the box with highest SVM score in each cluster
- IoU threshold = 0.3 (configurable)

#### 6. **Hat Overlay**
- Loads hat PNG with alpha channel
- Scales hat to 1.2× face width
- Positions brim slightly above face top
- **Optional rotation:** Detects eyes with Haar cascade, computes angle, rotates hat
- Alpha blending: respects transparency, clamps to image boundaries

---

## 📊 Performance & Benchmarks

### Expected Results (Toy Dataset)

| Metric       | Linear SVM | RBF SVM |
|-------------|------------|---------|
| Accuracy    | 0.88-0.93  | 0.90-0.95 |
| Precision   | 0.85-0.92  | 0.88-0.94 |
| Recall      | 0.87-0.94  | 0.89-0.95 |
| F1 Score    | 0.86-0.93  | 0.88-0.94 |
| ROC-AUC     | 0.92-0.97  | 0.93-0.98 |

*Results vary based on dataset quality and size.*

### Speed Benchmarks

| Operation                | Time (avg) | Hardware |
|-------------------------|-----------|----------|
| Feature extraction (1 ROI) | 5-10 ms | CPU (i5) |
| SVM inference (1 ROI)    | <1 ms   | CPU |
| Full frame (720p, 2 faces) | 40-60 ms | CPU |
| **Webcam FPS**          | **15-25** | CPU |

### Comparison: Linear vs RBF SVM

| Aspect           | Linear SVM | RBF SVM |
|-----------------|-----------|---------|
| Training time   | Fast      | Slower  |
| Inference speed | Fast      | Slower  |
| Accuracy        | Good      | Slightly better |
| Overfitting risk | Lower    | Higher (if not tuned) |
| **Recommendation** | **Default choice** | For small k or complex data |

---

## 🎨 Customizing the Hat

### Using Your Own Hat Image

1. **Create a PNG with transparency:**
   - Use GIMP, Photoshop, or online tools
   - Ensure it has an alpha channel (RGBA)
   - Recommended size: 400-800px width

2. **Replace the default:**
```bash
cp your_hat.png svm_orb_hat/assets/hat.png
```

3. **Adjust overlay parameters:**
```bash
python app.py infer \
  --hat assets/hat.png \
  --hat_scale 1.5 \      # Bigger hat
  --hat_offset -0.2 \    # Higher position
  --no_rotation          # Disable rotation
  --image test.jpg
```

### Hat Alignment Tips

- **`--hat_scale`:** Increase if hat is too small relative to face
- **`--hat_offset`:** Negative = above face, positive = lower
- **Eye-based rotation:** Works best with clear frontal faces and visible eyes
- If rotation fails (e.g., profile faces), use `--no_rotation`

---

## 🔧 Advanced Configuration

### Hyperparameter Tuning

**For better accuracy:**
```bash
python app.py train \
  --k 512 \              # Larger codebook (more expressive)
  --n_features 800 \     # More ORB keypoints
  --svm rbf \            # RBF kernel
  --max_desc 500000      # More descriptors for k-means
```

**For faster inference:**
```bash
python app.py train \
  --k 128 \              # Smaller codebook
  --n_features 300 \     # Fewer keypoints
  --svm linear           # Faster kernel
```

### Using Custom Haar Cascade

```bash
python app.py train \
  --cascade path/to/custom_cascade.xml \
  --pos_dir data/faces \
  --neg_dir data/non_faces
```

### Adjusting Detection Thresholds

```bash
python app.py infer \
  --conf_threshold 0.5 \   # Higher = fewer false positives
  --nms_threshold 0.2 \    # Lower = more aggressive NMS
  --image test.jpg
```

---

## 🐛 Troubleshooting

### Common Issues

**1. "No valid descriptors found"**
- **Cause:** Images too small, low contrast, or no textures
- **Solution:** Use larger images (>100×100), check image quality

**2. Low FPS on webcam**
- **Cause:** Too many ORB features or large k
- **Solution:** Reduce `--n_features` to 300, use `--k 128`, ensure Linear SVM

**3. Hat position is off**
- **Cause:** Face detector returns inaccurate boxes
- **Solution:** Adjust `--hat_offset` and `--hat_scale`, try `--no_rotation`

**4. Many false positives**
- **Cause:** SVM threshold too low or insufficient negative samples
- **Solution:** Increase `--conf_threshold`, add more negative samples

**5. Training fails with "empty cluster"**
- **Cause:** Not enough descriptors for k clusters
- **Solution:** Reduce `--k` or add more training images

---

## 🧪 Testing & Validation

### Acceptance Tests

Run these to verify the system:

1. **Training completes:** Train on 100+ faces and 100+ non-faces in <2 minutes
2. **Inference works:** `app.py infer` produces output with detected faces and hats
3. **Webcam runs:** Achieves ≥15 FPS with overlay toggle (`h` key)
4. **Test AUC ≥ 0.9:** Check `models/test_metrics.json` after training
5. **Code quality:** Run `flake8 svm_orb_hat/` or `ruff check svm_orb_hat/`

### Running Tests

```bash
# Check code style
pip install flake8
flake8 svm_orb_hat/ --max-line-length=100 --ignore=E501,W503

# Or use ruff (faster)
pip install ruff
ruff check svm_orb_hat/
```

---

## 📚 Understanding BoVW + SVM

### Why This Approach?

**Advantages:**
- ✅ **Interpretable:** Know exactly what features are used
- ✅ **Fast training:** Minutes, not hours
- ✅ **Low resource:** CPU only, no GPU needed
- ✅ **Explainable:** Can visualize keypoints, histograms, SVM decision boundary
- ✅ **Classical:** Educational, foundational CV technique

**Limitations:**
- ❌ Lower accuracy than deep learning (CNNs)
- ❌ Sensitive to viewpoint changes (profile faces harder)
- ❌ Requires careful feature engineering

### When to Use Classical CV vs Deep Learning

| Use Classical CV (this project) | Use Deep Learning (CNNs) |
|--------------------------------|-------------------------|
| Limited data (<1000 samples)   | Large dataset (>10k)    |
| Interpretability required      | Black-box acceptable    |
| CPU-only deployment            | GPU available           |
| Educational/research purposes  | Production systems      |
| Real-time on edge devices      | Cloud/server inference  |

---

## 📈 Improvement Ideas (Stretch Goals)

### Implemented Features
- ✅ ORB + BoVW + SVM pipeline
- ✅ NMS for clean detections
- ✅ Eye-based hat rotation
- ✅ Real-time webcam with FPS counter
- ✅ Comprehensive metrics and curves

### Future Enhancements
- 🔲 **Batch processing:** Process folders of images
- 🔲 **Video file support:** Extend `infer.py` for `.mp4` files
- 🔲 **ONNX export:** Convert SVM to ONNX for cross-platform deployment
- 🔲 **Feature comparison:** Benchmark ORB vs BRISK vs AKAZE
- 🔲 **GUI:** Simple Tkinter UI with buttons and sliders
- 🔲 **Landmark-based alignment:** Use dlib/MediaPipe for precise hat placement
- 🔲 **Color adaptation:** Match hat color to scene lighting
- 🔲 **Multi-class:** Detect and classify different hat types

---

## 📄 License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- **OpenCV:** For Haar Cascades and ORB implementation
- **scikit-learn:** For robust SVM and clustering algorithms
- **Classical CV literature:** Lowe (SIFT), Bay (SURF), Rublee (ORB), Csurka (BoVW)

---

## 📧 Contact & Contribution

For questions, issues, or improvements:
- Open an issue on the repository
- Submit pull requests for new features
- Share your results and datasets!

---

**Happy Face Detecting! 🎩👤**
