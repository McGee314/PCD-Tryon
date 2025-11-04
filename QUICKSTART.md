# Quick Start Guide - SVM+ORB Face Detector

## Fast Setup (5 minutes)

### 1. Install Dependencies
```bash
pip install opencv-python numpy scikit-learn joblib matplotlib
```

### 2. Run Setup Script
```bash
python setup.py
```

This creates:
- Directory structure
- Sample hat PNG asset
- Verifies Haar cascades

### 3. Prepare Dataset

**Option A: Use existing face dataset**
- Download LFW: http://vis-www.cs.umass.edu/lfw/
- Copy face images to `data/faces/`
- Copy/create non-face images in `data/non_faces/`

**Option B: Use your own images**
```bash
# Add at least 100 face images
cp path/to/face_images/* data/faces/

# Add at least 100 non-face images (backgrounds, objects, etc.)
cp path/to/background_images/* data/non_faces/
```

### 4. Train the Model
```bash
cd svm_orb_hat
python app.py train \
  --pos_dir ../data/faces \
  --neg_dir ../data/non_faces \
  --k 256 \
  --svm linear
```

Training time: ~1-3 minutes for 200 samples

### 5. Test on an Image
```bash
python app.py infer \
  --image ../path/to/test.jpg \
  --out result.jpg \
  --hat assets/hat.png \
  --show
```

### 6. Try Webcam Mode
```bash
python app.py webcam \
  --camera 0 \
  --hat assets/hat.png
```

Press `h` to toggle hat, `q` to quit.

---

## Quick Examples

### Train with RBF SVM (more accurate)
```bash
python app.py train \
  --pos_dir ../data/faces \
  --neg_dir ../data/non_faces \
  --svm rbf \
  --k 512
```

### Evaluate on test set
```bash
python app.py eval \
  --pos_dir ../data/faces \
  --neg_dir ../data/non_faces \
  --report ../reports/metrics.json \
  --pr ../reports/curves.png
```

### Batch inference on folder
```bash
for img in ../test_images/*.jpg; do
  python app.py infer --image "$img" --out "results/$(basename $img)" --hat assets/hat.png
done
```

---

## Troubleshooting

**"ModuleNotFoundError: No module named 'cv2'"**
```bash
pip install opencv-python
```

**"No face samples found"**
- Make sure images are in `data/faces/` with extensions: .jpg, .jpeg, .png, .bmp

**"Training is slow"**
- Reduce `--k` to 128
- Reduce `--max_desc` to 100000
- Use `--svm linear` instead of `rbf`

**"Low FPS on webcam"**
- Reduce `--n_features` to 300
- Use smaller codebook: `--k 128`
- Ensure you trained with `--svm linear`

**"Hat position is wrong"**
- Adjust `--hat_offset` (try -0.2 or -0.05)
- Adjust `--hat_scale` (try 1.5 or 0.9)

---

## Performance Tips

**For Speed:**
- Linear SVM
- k=128 codebook
- n_features=300

**For Accuracy:**
- RBF SVM
- k=512 codebook
- n_features=800
- More training data

---

## File Locations After Training

```
svm_orb_hat/models/
├── codebook.pkl          # K-means visual vocabulary
├── svm.pkl              # Trained SVM classifier
├── scaler.pkl           # Feature standardization
├── config.json          # Training configuration
├── test_metrics.json    # Evaluation metrics
└── test_curves.png      # ROC and PR curves
```

---

## Next Steps

1. **Improve accuracy:**
   - Add more diverse training samples (different lighting, angles)
   - Increase codebook size (`--k 512`)
   - Try RBF SVM
   - Balance positive/negative samples

2. **Customize hat:**
   - Replace `assets/hat.png` with your own (must have alpha channel)
   - Use GIMP/Photoshop to create transparent PNGs
   - Adjust `--hat_scale` and `--hat_offset`

3. **Deploy:**
   - Run `app.py webcam` for real-time detection
   - Process videos: modify `infer.py` to support video files
   - Integrate into your application using the pipeline modules

4. **Explore:**
   - Open `notebooks/EDA.ipynb` for detailed analysis
   - Visualize ORB keypoints and BoVW histograms
   - Compare Linear vs RBF SVM performance

---

For full documentation, see **README.md**
