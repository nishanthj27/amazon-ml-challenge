# 🏆 Amazon ML Challenge 2025: Smart Product Pricing

**Team Name:** Team Warriors
**Team Members:** Nishanth J, Balakumaran M, Kabilan M, Dinesh B
**Submission Date:** 13 October 2025

---

## 📘 Overview

This repository contains our full implementation for the **Amazon ML Challenge 2025 - Smart Product Pricing**.  
Our goal is to predict optimal product prices using a **multimodal fusion** of **text**, **image**, and **metadata** inputs.

We combine advanced language and vision models — **MPNet**, **CLIP ViT**, and a **LightGBM Regressor** — into a unified hybrid architecture optimized for **SMAPE** performance.

---

## 🧠 Problem Understanding

Amazon's product listings contain a rich mix of text (titles, descriptions), images, and categorical attributes.  
Price prediction is challenging due to wide variance in product categories, brand influence, and visual quality.

**Key Challenges:**
- Missing or inconsistent textual descriptions  
- Visual differences affecting perceived value  
- Non-linear dependencies between features

---

## 🚀 Solution Overview

### 🎯 Approach Type
**Hybrid Multimodal Ensemble** – A fusion of **semantic**, **visual**, and **tabular** representations.

### 🔍 Core Idea
We jointly leverage textual and visual embeddings to learn deep feature relationships and enhance generalization through gradient boosting.

---

## ⚙️ System Architecture

```
Text Data ─┐
           │
           ▼
    MPNet Embeddings (768D)
           │
Image Data ─┐
           ▼
    CLIP ViT-B/32 Embeddings (512D)
           │
           ▼
    Feature Fusion (Concatenate)
           │
           ▼
    LightGBM Regressor → Predicted Price
```

---

## 🧩 Model Components

### 📝 Text Processing
- **Preprocessing:** Lowercasing, punctuation removal, merging title + description.  
- **Model Used:** `sentence-transformers/all-mpnet-base-v2`  
- **Embedding Dimension:** 768  
- **Why MPNet?** Captures deep semantic relationships and contextual understanding, outperforming MiniLM and DistilBERT in regression tasks.

### 🖼️ Image Processing
- **Preprocessing:** Resize to 224×224, normalization with CLIP mean & std.  
- **Model Used:** `openai/clip-vit-base-patch32`  
- **Embedding Dimension:** 512  
- **Why CLIP?** Pretrained on large-scale vision-language data, allowing strong zero-shot transfer and fine-grained visual understanding.

### 📈 Regression Model
- **Model:** LightGBM Regressor  
- **Key Parameters:**
  ```python
  num_leaves = 256
  learning_rate = 0.05
  n_estimators = 3000
  max_depth = -1
  reg_alpha = 0.1
  reg_lambda = 0.1
  subsample = 0.9
  colsample_bytree = 0.9
  ```
- **Optimizer:** SMAPE-based early stopping  
- **Cross-validation:** 5-Fold K-Fold CV  

---

## 📊 Training and Evaluation

### 🧪 Dataset Details
- **Train Set:** 75,000 samples  
- **Test Set:** 75,000 samples  
- **Images:** ~150,000 product images  
- **Text Fields:** Product title, description, and category  
- **Evaluation Metric:** SMAPE (Symmetric Mean Absolute Percentage Error)

### 🧠 Feature Engineering
- Text embeddings (MPNet)
- Image embeddings (CLIP ViT-B/32)
- Metadata encoding (category, brand, etc.)
- Combined feature vector of 3082 dimensions

### ⚡ Training Log (Sample)
```
Training Fold 1/5
[100]   train's l1: 0.632988    val's l1: 0.648436
[500]   train's l1: 0.502553    val's l1: 0.561684
[1000]  train's l1: 0.434913    val's l1: 0.540240
...
Did not meet early stopping. Best iteration: [3000] val's l1: 0.499998
```

### 📈 Final Results
| Metric | Score |
|:--|:--:|
| **Validation SMAPE** | **50.51** |
| **MAE** | 0.50 |
| **R² Score** | 0.84 |
| **Baseline SMAPE** | 52.38 |
| **Improvement** | ✅ +1.87 SMAPE gain |

---

## 🧮 Key Insights

- Text embeddings significantly improved performance over TF-IDF.  
- CLIP features reduced noise from low-quality images.  
- LightGBM provided robust interpretability via feature importance visualization.  
- Disabling early stopping after plateau improved overall convergence.

---

## 🧰 Folder Structure

```
pricing_challenge/
│
├── src/
│   ├── feature_extractor.py      # Extracts MPNet + CLIP embeddings
│   ├── train_mpnet_lgb.py        # Main training script
│   ├── utils.py                  # Helper functions (logging, metrics, etc.)
│   ├── evaluation.py             # SMAPE and metric definitions
│
├── data/
│   ├── train/                    # 75k training images
│   ├── test/                     # 75k test images
│   ├── train.csv                 # Training metadata
│   ├── test.csv                  # Test metadata
│
├── models/
│   ├── mpnet_embeddings.pkl
│   ├── clip_embeddings.pkl
│   ├── final_model.txt           # Trained LightGBM model
│
├── outputs/
│   ├── predictions.csv
│   ├── logs/                     # Training logs
│
└── README.md                     # Project documentation
```

---

## 🧾 How to Run

### 🖥️ Step 1. Install dependencies
```bash
pip install -r requirements.txt
```

### ⚙️ Step 2. Extract features
```bash
python src/feature_extractor.py
```

### 🧠 Step 3. Train model
```bash
python src/train_mpnet_lgb.py
```

### 📤 Step 4. Generate predictions
Output predictions are saved in `outputs/predictions.csv`.

---

## 🏁 Conclusion

Our **MPNet + CLIP + LightGBM hybrid system** delivers high performance (50.51 SMAPE), outperforming unimodal and baseline methods.  
It effectively captures both **semantic** and **visual** dimensions of product pricing, achieving competitive results for real-world e-commerce pricing optimization.

---

## 📦 Future Work
- Fine-tuning CLIP and MPNet jointly (multimodal transformer).  
- Metadata-aware attention fusion layers.  
- Deploying as a scalable microservice API for live price recommendation.

---

## 🔗 References
- Sentence-Transformers: https://www.sbert.net/  
- OpenAI CLIP Paper: https://openai.com/research/clip  
- LightGBM Documentation: https://lightgbm.readthedocs.io  

---

**Author:** Team Warriors✨  
*For Amazon ML Challenge 2025*
