# 📊 Glasses Try-On System Architecture

Visualisasi lengkap alur sistem dari input hingga output.

---

## 🎯 High-Level Overview

```
┌─────────────────┐
│  Input Image    │
│  or Webcam      │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│                 FACE DETECTION PIPELINE                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │ Haar Cascade │→ │ ORB Features │→ │ BoVW Encode  │  │
│  │ ROI Proposal │  │  Extraction  │  │  (Codebook)  │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
│           │                │                 │           │
│           ▼                ▼                 ▼           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  Candidate   │  │  500 ORB     │  │ 256-dim      │  │
│  │  Face ROIs   │  │  Keypoints   │  │ Histogram    │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
         ┌────────────────────────────┐
         │    SVM Classification      │
         │  (Linear or RBF Kernel)    │
         │   Decision Score: 0.0-1.0  │
         └────────┬───────────────────┘
                  │
                  ▼
         ┌────────────────────────────┐
         │ Non-Maximum Suppression    │
         │   (IoU Threshold = 0.3)    │
         │   Rank by SVM Score        │
         └────────┬───────────────────┘
                  │
                  ▼
         ┌────────────────────────────┐
         │  Detected Face Boxes       │
         │  [(x, y, w, h, score), ...]│
         └────────┬───────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────┐
│              GLASSES OVERLAY PIPELINE                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │ Eye Detection│→ │  Compute     │→ │  Scale &     │  │
│  │ (Haar Cascade)│  │  Distance &  │  │  Rotate      │  │
│  │              │  │  Angle       │  │  Glasses     │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
│           │                │                 │           │
│           ▼                ▼                 ▼           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  Left Eye    │  │ Eye Distance │  │ Glasses PNG  │  │
│  │  Right Eye   │  │ Rotation θ   │  │ Transformed  │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
         ┌────────────────────────────┐
         │  Position Glasses Bridge   │
         │  at Nose (between eyes)    │
         │  Horizontal: Center        │
         │  Vertical: 40% from top    │
         └────────┬───────────────────┘
                  │
                  ▼
         ┌────────────────────────────┐
         │    Alpha Blending          │
         │  α·glasses + (1-α)·bg      │
         │  Boundary Clamping         │
         └────────┬───────────────────┘
                  │
                  ▼
         ┌────────────────────────────┐
         │    Output Image with       │
         │    Glasses Overlay         │
         └────────────────────────────┘
```

---

## 🔍 Detailed Component Flow

### 1. Face Detection Pipeline

```
INPUT: BGR Image (H × W × 3)
    │
    ├─► Convert to Grayscale
    │
    ├─► Haar Cascade Detection
    │   ├── scaleFactor: 1.1
    │   ├── minNeighbors: 3-5
    │   └── Output: [(x, y, w, h), ...]
    │
    ├─► Resize ROIs to 128×128
    │
    ├─► ORB Feature Extraction
    │   ├── nfeatures: 500
    │   ├── Output: Binary descriptors (N × 32 bytes)
    │   └── Handle zero keypoints: uniform histogram
    │
    ├─► BoVW Encoding
    │   ├── Load codebook (k=256 centroids)
    │   ├── Assign descriptors to nearest centroid
    │   ├── Build histogram (256 bins)
    │   └── L1 normalization
    │
    ├─► SVM Classification
    │   ├── Input: 256-dim feature vector
    │   ├── StandardScaler transform
    │   ├── SVM decision function
    │   └── Output: Score (higher = more confident face)
    │
    ├─► Non-Maximum Suppression
    │   ├── Compute IoU between all boxes
    │   ├── Suppress boxes with IoU > 0.3
    │   └── Keep highest-scoring box per cluster
    │
OUTPUT: Detected faces [(x, y, w, h, score), ...]
```

### 2. Glasses Overlay Pipeline

```
INPUT: Face Box (x, y, w, h) + Frame
    │
    ├─► Extract Face ROI from Frame
    │   └── roi = frame[y:y+h, x:x+w]
    │
    ├─► Eye Detection (Haar Cascade)
    │   ├── Search in upper 60% of face
    │   ├── scaleFactor: 1.1
    │   ├── minNeighbors: 5
    │   ├── minSize: (20, 20)
    │   ├── maxSize: (80, 80)
    │   ├── Sort by x-coordinate (left/right)
    │   └── Output: Left eye (x1, y1), Right eye (x2, y2)
    │
    ├─► Compute Eye Metrics
    │   ├── Distance: d = √((x2-x1)² + (y2-y1)²)
    │   ├── Angle: θ = arctan2(y2-y1, x2-x1)
    │   └── Center: (cx, cy) = ((x1+x2)/2, (y1+y2)/2)
    │
    ├─► Scale Glasses
    │   ├── Target width: w_glasses = d × 2.5
    │   ├── Aspect ratio: h_glasses = w × (orig_h/orig_w)
    │   └── cv2.resize(glasses, (w_glasses, h_glasses))
    │
    ├─► Rotate Glasses
    │   ├── Rotation matrix: cv2.getRotationMatrix2D(center, θ, 1.0)
    │   ├── Compute new bounding box
    │   └── cv2.warpAffine with BORDER_CONSTANT
    │
    ├─► Position Bridge
    │   ├── Horizontal: x_bridge = cx - w_glasses/2
    │   ├── Vertical: y_bridge = cy - (h_glasses × 0.4)
    │   └── Bridge at 40% from top of glasses
    │
    ├─► Alpha Blending
    │   ├── Clamp overlay to frame bounds
    │   ├── Extract alpha channel (0-1 normalized)
    │   ├── result = α·fg_bgr + (1-α)·bg_bgr
    │   └── Paste into frame at computed position
    │
OUTPUT: Frame with Glasses Overlay
```

---

## 📊 Data Flow Diagram

```
┌──────────────────────────────────────────────────────────────┐
│                        TRAINING PHASE                         │
├──────────────────────────────────────────────────────────────┤
│                                                               │
│  data/faces/          data/non_faces/                        │
│  (1,336 images)       (2,000+ images)                        │
│        │                     │                                │
│        └─────────┬───────────┘                                │
│                  │                                            │
│                  ▼                                            │
│        ┌──────────────────────┐                              │
│        │  Haar Cascade ROI    │                              │
│        │  Proposal            │                              │
│        └──────────┬───────────┘                              │
│                   │                                           │
│                   ▼                                           │
│        ┌──────────────────────┐                              │
│        │  Positive ROIs +     │                              │
│        │  Negative ROIs       │                              │
│        │  (Balanced dataset)  │                              │
│        └──────────┬───────────┘                              │
│                   │                                           │
│                   ▼                                           │
│        ┌──────────────────────┐                              │
│        │  Train/Val/Test      │                              │
│        │  Split (70/15/15)    │                              │
│        └──────────┬───────────┘                              │
│                   │                                           │
│          ┌────────┴────────┐                                 │
│          │                 │                                 │
│          ▼                 ▼                                 │
│  ┌──────────────┐   ┌──────────────┐                        │
│  │ ORB Extract  │   │  k-means     │                        │
│  │ Descriptors  │──►│  Clustering  │                        │
│  └──────────────┘   │  (k=256)     │                        │
│                     └──────┬───────┘                         │
│                            │                                 │
│                            ▼                                 │
│                   ┌──────────────────┐                       │
│                   │  Codebook.pkl    │                       │
│                   │  (256 centroids) │                       │
│                   └──────────────────┘                       │
│                            │                                 │
│                            ▼                                 │
│                   ┌──────────────────┐                       │
│                   │  BoVW Encoding   │                       │
│                   │  (All ROIs)      │                       │
│                   └──────┬───────────┘                       │
│                          │                                   │
│                          ▼                                   │
│                   ┌──────────────────┐                       │
│                   │  SVM Training    │                       │
│                   │  + GridSearchCV  │                       │
│                   └──────┬───────────┘                       │
│                          │                                   │
│                          ▼                                   │
│            ┌─────────────────────────────┐                   │
│            │  models/                    │                   │
│            │  ├── svm.pkl                │                   │
│            │  ├── codebook.pkl           │                   │
│            │  ├── scaler.pkl             │                   │
│            │  ├── metrics.json           │                   │
│            │  └── splits.json            │                   │
│            └─────────────────────────────┘                   │
└──────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────┐
│                       INFERENCE PHASE                         │
├──────────────────────────────────────────────────────────────┤
│                                                               │
│  Input: Image or Webcam Frame                                │
│            │                                                  │
│            ▼                                                  │
│  ┌──────────────────────┐                                    │
│  │  Load Models         │                                    │
│  │  - svm.pkl           │                                    │
│  │  - codebook.pkl      │                                    │
│  │  - scaler.pkl        │                                    │
│  └──────────┬───────────┘                                    │
│             │                                                 │
│             ▼                                                 │
│  ┌──────────────────────┐                                    │
│  │  Face Detection      │                                    │
│  │  Pipeline            │                                    │
│  │  (Haar + ORB + SVM)  │                                    │
│  └──────────┬───────────┘                                    │
│             │                                                 │
│             ▼                                                 │
│  ┌──────────────────────┐                                    │
│  │  Detected Faces      │                                    │
│  │  [(x,y,w,h,score)]   │                                    │
│  └──────────┬───────────┘                                    │
│             │                                                 │
│             ▼                                                 │
│  ┌──────────────────────┐                                    │
│  │  For Each Face:      │                                    │
│  │  1. Detect Eyes      │                                    │
│  │  2. Scale Glasses    │                                    │
│  │  3. Rotate Glasses   │                                    │
│  │  4. Position Bridge  │                                    │
│  │  5. Alpha Blend      │                                    │
│  └──────────┬───────────┘                                    │
│             │                                                 │
│             ▼                                                 │
│  ┌──────────────────────┐                                    │
│  │  Output Frame        │                                    │
│  │  with Glasses        │                                    │
│  └──────────────────────┘                                    │
└──────────────────────────────────────────────────────────────┘
```

---

## 🎯 Key Algorithms

### ORB Feature Extraction
```
Input: Grayscale 128×128 ROI
    │
    ├─► FAST Keypoint Detection
    │   └── Detect corners with threshold
    │
    ├─► Orientation Assignment
    │   └── Compute intensity centroid (rotation invariant)
    │
    ├─► BRIEF Descriptor
    │   ├── 256 binary tests
    │   ├── Rotated according to orientation
    │   └── Output: 32-byte binary descriptor
    │
Output: List of (keypoint, descriptor) pairs
```

### Bag of Visual Words
```
Training:
    1. Collect all ORB descriptors from training set
    2. Sample max_desc descriptors (e.g., 100,000)
    3. k-means clustering (k=256)
    4. Save centroids as codebook

Encoding:
    Input: ROI descriptors (N × 32 bytes)
        │
        ├─► Compute distance to each centroid
        │   └── Hamming distance for binary descriptors
        │
        ├─► Assign each descriptor to nearest centroid
        │   └── Build histogram (256 bins)
        │
        ├─► L1 Normalization
        │   └── histogram /= sum(histogram)
        │
    Output: 256-dim feature vector
```

### SVM Classification
```
Training:
    Input: X_train (BoVW vectors), y_train (labels)
        │
        ├─► StandardScaler
        │   └── mean=0, std=1 normalization
        │
        ├─► GridSearchCV
        │   ├── Hyperparameters: C ∈ {0.1, 1, 10, 100}
        │   ├── 5-fold cross-validation
        │   └── Select best C
        │
        ├─► Train LinearSVC or SVC(RBF)
        │   └── Find optimal hyperplane
        │
    Output: Trained SVM + Scaler

Inference:
    Input: BoVW vector (256-dim)
        │
        ├─► StandardScaler.transform(X)
        │
        ├─► SVM.decision_function(X)
        │   └── Distance to hyperplane
        │
    Output: Score (positive = face, negative = non-face)
```

### Non-Maximum Suppression
```
Input: Boxes [(x, y, w, h, score), ...]
    │
    ├─► Sort by score (descending)
    │
    ├─► For each box:
    │   ├── If not suppressed:
    │   │   ├── Keep this box
    │   │   └── Suppress all overlapping boxes (IoU > threshold)
    │   └── Else: Skip
    │
Output: Filtered boxes (non-overlapping)

IoU Computation:
    intersection = overlap area
    union = area1 + area2 - intersection
    IoU = intersection / union
```

---

## 🎨 Glasses Overlay Mathematics

### Eye Detection
```
Face ROI: (x, y, w, h)
Upper region: roi[0:int(h*0.6), :]  # Top 60%

Haar Cascade → [(ex1, ey1, ew1, eh1), (ex2, ey2, ew2, eh2), ...]

Sort by x-coordinate:
    left_eye = min(eyes, key=lambda e: e[0])
    right_eye = max(eyes, key=lambda e: e[0])

Eye centers (in face ROI coords):
    left_center = (ex1 + ew1/2, ey1 + eh1/2)
    right_center = (ex2 + ew2/2, ey2 + eh2/2)

Convert to frame coords:
    left_abs = (x + left_center[0], y + left_center[1])
    right_abs = (x + right_center[0], y + right_center[1])
```

### Scaling & Rotation
```
Inter-eye distance:
    d = √((right_x - left_x)² + (right_y - left_y)²)

Glasses width:
    w_glasses = d × scale_factor  (default: 2.5)

Aspect-preserving height:
    h_glasses = w_glasses × (orig_h / orig_w)

Rotation angle:
    θ = arctan2(right_y - left_y, right_x - left_x)
    θ_deg = θ × (180 / π)

Rotation matrix:
    M = [cos(θ)  -sin(θ)  tx]
        [sin(θ)   cos(θ)  ty]
    
    where tx, ty adjust for new bounding box
```

### Positioning
```
Eye center (between eyes):
    cx = (left_x + right_x) / 2
    cy = (left_y + right_y) / 2

Bridge position (40% from top of glasses):
    x_bridge = cx - w_glasses / 2
    y_bridge = cy - (h_glasses × 0.4)

This positions the bridge slightly below eye centers,
naturally over the nose.
```

### Alpha Blending
```
Foreground: glasses (BGRA)
Background: frame (BGR)

Extract alpha channel:
    alpha = glasses[:, :, 3] / 255.0  # Normalize to [0, 1]

Extract BGR:
    fg_bgr = glasses[:, :, :3]
    bg_bgr = background[y1:y2, x1:x2]

Blend:
    result = alpha[:, :, np.newaxis] × fg_bgr + 
             (1 - alpha[:, :, np.newaxis]) × bg_bgr

Clamp to [0, 255]:
    result = result.astype(np.uint8)
```

---

## 📈 Performance Characteristics

### Training Complexity
```
ORB Extraction:    O(N × P)    N=images, P=pixels
k-means:           O(I × K × D) I=iterations, K=clusters, D=descriptors
BoVW Encoding:     O(N × D × K) 
SVM Training:      O(N² × F)    F=features (256)
Total:             ~2-3 minutes on CPU
```

### Inference Latency
```
Per Frame:
├── Haar Cascade:    ~5-10ms
├── ORB Extract:     ~10-15ms per ROI
├── BoVW Encode:     ~5ms per ROI
├── SVM Classify:    ~1ms per ROI
├── NMS:             ~1ms
├── Eye Detection:   ~5-10ms per face
├── Glasses Overlay: ~2-5ms per face
└── Total:           ~30-60ms → 15-30 FPS
```

### Memory Footprint
```
Models:
├── SVM:             ~500 KB
├── Codebook:        ~250 KB (256 × 32 bytes × 32)
├── Scaler:          ~5 KB
└── Total:           ~1 MB

Runtime (per frame):
├── Input frame:     ~3 MB (1280×720×3)
├── ROIs:            ~50 KB per ROI
├── Features:        ~2 KB per ROI (256 × float64)
└── Peak:            ~5-10 MB
```

---

Arsitektur ini optimal untuk:
- ✅ Real-time performance (≥15 FPS)
- ✅ Low memory footprint (~10 MB)
- ✅ Classical CV (no GPU required)
- ✅ Accurate eye-based positioning
