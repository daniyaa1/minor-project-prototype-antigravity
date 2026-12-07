# OODA Medical Vision Defense Framework — Local Research Prototype

**Project Title:** Securing Medical Vision Classifiers via Multi-Tiered Agentic OODA Defense Frameworks: Evaluating Spatial Manifold Anomaly Detection and Epistemic Triage  
**Authors:** Ameera Nausin, Daniya Ishteyaque  
**Institution:** Amity School of Engineering & Technology, Amity University, Kolkata  

> **Disclaimer:** Research demonstration only. This prototype is not a medical diagnostic tool and must not be used for clinical decisions. All uploaded images are processed locally (`127.0.0.1:8501`).

---

## 1. Architecture & Implementation Mapping

This Streamlit application directly reuses the project's existing implementations under `../src/` without altering the original research notebooks or experimental outputs:

- **Classifier Backbone:** `DenseNet-121` (`timm.create_model('densenet121', pretrained=False, num_classes=4)`, `6,957,956` parameters)
- **Classes (exact checkpoint order):** `Glioma`, `Meningioma`, `No Tumor`, `Pituitary`
- **Preprocessing (`services/preprocessing.py`):** Resize to `224 x 224`, RGB conversion, `[0, 1]` pixel scaling, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) applied once before model inference
- **Adversarial Attacks (`src/utils/attack_utils.py`):** Pixel-space `[0, 1]` FGSM and PGD (`2/255`, `4/255`, `8/255`, `16/255`; PGD-10 for integrated defense eval or PGD-20 for benchmark eval)
- **Stage 1 — Observe:**
  1. Denoising Autoencoder (`MRIDenoisingAutoencoder`, `dae_weights.pth`) → `S_pixel`
  2. Regularized Class-Conditioned Mahalanobis (`FeatureMahalanobisDetector`, `1024-D`, `1e-4 * I`) → `S_feature`
  3. Spatial Isolation Forest (`SpatialPatchIsolationForest`, `49` vectors of `1024-D` from DenseBlock 4, `100` trees, `max_samples=256`, `random_state=42`) → `S_spatial` + `7x7` spatial heatmap
- **Stage 2 — Orient:** `MCDropoutDenseNet` (`p=0.20`, `T=10` stochastic passes) → `sigma2_MC`
- **Stage 3 — Decide:** `XGBoostRiskClassifier` on `R = [S_pixel, S_feature, S_spatial, sigma2_MC]` → Action `0`, `1`, or `2`
- **Stage 4 — Act (`src/act/mitigation.py`):**
  - **Action 0 (`PASS`):** No mitigation applied; classified directly by DenseNet-121.
  - **Action 1 (`REPAIR`):** 2D DWT (`db4`, level `2`) with BayesShrink soft-thresholding and `waverec2` reconstruction, followed by DenseNet-121 re-evaluation.
  - **Action 2 (`QUARANTINE`):** Output withheld from automated diagnosis and flagged for human review.

---

## 2. Checkpoints & Path Configuration

### Currently Verified Local Checkpoints
- `DenseNet121_brain_tumor.pth` — verified (`6,957,956` parameters)
- `dae_weights.pth` — verified (`MRIDenoisingAutoencoder`)
- `Brain_Tumor_MRI_Dataset_Final` — verified (`4,160` train / `892` val / `889` test)

### Note on Notebook 05 In-Memory Artifacts
In `../experiments/05_master_integrated_ooda_pipeline_executed.ipynb`, the Mahalanobis statistics, Spatial Isolation Forest, and XGBoost risk classifier were fitted in memory on Colab without exporting standalone `.pth`/`.pkl` files.

Per strict research integrity rules, the prototype **never** fabricates weights, thresholds, or decisions. When `mahalanobis_params.pth`, `token_forest.pkl`, or `xgboost_meta_classifier.pkl` are absent on disk, the UI reports their exact missing paths, halts cleanly at the Decide stage, and keeps the **Developer-Only Testing Mode** separated so every Act path (`Pass`, `Wavelet Repair`, `Quarantine`) can still be tested honestly.

If you want to export those three deterministic Notebook 05 artifacts from your local `Brain_Tumor_MRI_Dataset_Final` (`SEED=42`) before your evaluation demo, run:

```bash
./.venv/bin/python scripts/export_reference_artifacts.py
```

### Customizing Paths
Copy `.env.example` to `.env` (optional) or set environment variables:
- `OODA_DENSENET_CHECKPOINT`
- `OODA_DAE_CHECKPOINT`
- `OODA_MAHALANOBIS_CHECKPOINT`
- `OODA_ISOLATION_FOREST_CHECKPOINT`
- `OODA_XGBOOST_CHECKPOINT`
- `OODA_DATASET_ROOT`

Or place checkpoint files directly in `./checkpoints/`.

---

## 3. Installation & Setup

From the `Prototype/` directory:

```bash
python3 -m venv --system-site-packages .venv
./.venv/bin/pip install -r requirements.txt
```

*(A local `.venv` with `timm`, `xgboost`, `torch`, `torchvision`, `scikit-learn`, `PyWavelets`, and `streamlit` is already configured in this workspace.)*

---

## 4. Launch Command (Single Command)

Run locally bound to `127.0.0.1:8501`:

```bash
./.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://localhost:8501` in your browser.

---

## 5. Demonstration Guide

1. **Upload an MRI Scan:** Upload a `.png`, `.jpg`, or `.jpeg` brain MRI (or expand the optional local holdout test scan selector).
2. **Inspect Baseline Prediction:** Review the predicted class and uncalibrated softmax scores across `Glioma`, `Meningioma`, `No Tumor`, and `Pituitary`.
3. **Simulate an Adversarial Attack:** Choose `FGSM` or `PGD` (`PGD-10` or `PGD-20`) and an epsilon from `{2/255, 4/255, 8/255, 16/255}`, then click **Generate Adversarial Image**.
4. **Run OODA Defense:** Select whether to feed the adversarial or clean MRI into the pipeline and click **Run OODA Defense**.
5. **Interpret the Three Actions:**
   - **Action 0 — Pass:** Low anomaly/uncertainty risk; scan passes unmodified to DenseNet-121.
   - **Action 1 — Repair:** Moderate perturbation risk; 2D `db4` level-2 BayesShrink wavelet denoising is applied and the scan is re-classified.
   - **Action 2 — Quarantine:** High adversarial risk; automated diagnosis is withheld and the scan is flagged for human expert review.

---

## 6. Running Automated Tests

```bash
./.venv/bin/python -m unittest discover -s tests -v
```
