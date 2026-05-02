# Multimodal Dyslexia Risk Detection Using Handwriting and Eye-Tracking Data

This repository contains the source code, notebooks, and datasets used for a graduation project on **AI-based dyslexia risk detection** using two complementary behavioral modalities:

1. **Handwriting images** — character-level and sentence-level visual analysis using CNN and transfer-learning models.
2. **Eye-tracking recordings** — gaze-sequence modeling and engineered eye-movement feature classification using deep learning and classical machine learning.

The project investigates whether machine learning and deep learning models can provide a low-cost, non-invasive, and scalable screening pipeline for identifying dyslexia-related risk patterns from handwriting and reading behavior.

> **Important note:** This project is intended for research and educational screening support only. It is **not a clinical diagnostic tool** and should not be used as a substitute for professional assessment by qualified specialists.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Main Contributions](#main-contributions)
- [Repository Structure](#repository-structure)
- [Dataset Description](#dataset-description)
  - [Handwriting Dataset](#handwriting-dataset)
  - [Eye-Tracking Dataset](#eye-tracking-dataset)
- [Methodology](#methodology)
  - [Handwriting-Based Models](#handwriting-based-models)
  - [Eye-Tracking-Based Models](#eye-tracking-based-models)
- [Experimental Results](#experimental-results)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Recommended GitHub Data Handling](#recommended-github-data-handling)
- [Future Work](#future-work)
- [Team and Supervision](#team-and-supervision)
- [Disclaimer](#disclaimer)

---

## Project Overview

Dyslexia is a learning difficulty that affects reading, spelling, and decoding ability. Traditional screening and diagnostic methods often require trained specialists, standardized tests, and controlled educational or clinical settings. These constraints can make early screening expensive, slow, and difficult to scale.

This project explores an AI-based alternative by analyzing behavioral signals associated with dyslexia risk:

- **Handwriting patterns**, such as letter reversals, irregular spacing, distorted characters, and sentence-level structural inconsistencies.
- **Eye-movement behavior**, such as fixation duration, saccade behavior, gaze dispersion, regressions, and temporal reading patterns.

The system is designed as a multimodal research framework, where each modality is first modeled independently and then compared according to classification performance, interpretability, and practical deployment potential.

---

## Main Contributions

- Built multiple handwriting-based dyslexia risk classifiers using CNNs and transfer learning.
- Developed character-level models for identifying normal, reversed, and corrected handwriting patterns.
- Developed sentence-level models for binary dyslexia-risk classification.
- Implemented a dual-path fusion model combining sentence-level and character-level handwriting evidence.
- Extracted subject-level eye-tracking features from raw gaze recordings.
- Built eye-tracking classifiers using SVM, Logistic Regression, Random Forest, XGBoost, LSTM, BiLSTM, and CNN-LSTM.
- Compared classical machine learning and deep learning approaches for both visual and gaze-based dyslexia risk detection.

---

## Repository Structure

A clean recommended structure for this repository is:

```text
.
├── README.md
├── notebooks/
│   ├── handwriting/
│   │   ├── LeNet_Final.ipynb
│   │   ├── ConvNeXt_Tiny_Dyslexia_Hand.ipynb
│   │   ├── dyslexia-detection-mn-small_checkpoint.ipynb
│   │   ├── alex_final.ipynb
│   │   ├── DenseNet_final.ipynb
│   │   ├── EfficientNetB3_final.ipynb
│   │   ├── MobileNetv3_Small_final.ipynb
│   │   └── Fuision.ipynb
│   │
│   └── eye_tracking/
│       ├── eye-tracking-sequential-models.ipynb
│       ├── ET_Logistics.ipynb
│       ├── ET_rf.ipynb
│       ├── ET_xgboost.ipynb
│       ├── ET_svmRFEc001.ipynb
│       ├── ET_svmc001.ipynb
│       ├── ET_svmc01.ipynb
│       ├── ET_svmc1.ipynb
│       ├── ET_svmc10.ipynb
│       └── ET_svmc100.ipynb
│
├── data/
│   ├── handwriting/
│   │   ├── character_level/
│   │   └── sentence_level/
│   │       ├── normal/
│   │       └── dyslexic/
│   │           ├── 25/
│   │           ├── 50/
│   │           └── 75/
│   │
│   └── eye_tracking/
│       └── RecordingData.zip
│
├── models/
│   └── saved_checkpoints/
│
├── reports/
│   └── Graduation_Thesis.pdf
│
├── requirements.txt
└── .gitignore
```

> The original notebooks contain some Google Colab, Kaggle, and local file paths. Update the dataset paths according to your local repository structure before running them.

---

## Dataset Description

### Handwriting Dataset

The handwriting branch uses both character-level and sentence-level datasets.

#### 1. Character-Level Handwriting Data

The character-level dataset is organized into three handwriting categories:

| Class       | Description                                                                           |
| ----------- | ------------------------------------------------------------------------------------- |
| `Normal`    | Standard handwritten characters without dyslexic-style distortions.                   |
| `Reversal`  | Mirrored or reversed character samples, representing common letter-reversal patterns. |
| `Corrected` | Samples where dyslexic writers attempted to correct reversed or malformed characters. |

Has the following distribution:

| Split    | Normal | Reversal | Corrected |
| -------- | -----: | -------: | --------: |
| Training | 39,334 |   46,781 |    65,534 |
| Test     | 19,557 |   17,882 |    19,284 |

The character dataset was built using a combination of benchmark and community-sourced handwriting data, including uppercase samples from NIST Special Database 19 and lowercase samples from a public handwriting dataset. Additional dyslexic handwriting samples were included to support realistic dyslexia-related handwriting patterns.

#### 2. Sentence-Level Synthetic Handwriting Data

The sentence-level dataset was generated to support binary dyslexia-risk classification at the full-sentence image level.

The generation process included:

- Creating 5,030 unique English sentences.
- Rendering each sentence as a handwriting-style image.
- Creating a normal version of each sentence.
- Creating dyslexic-style distorted versions using probabilistic character swaps.

The synthetic dyslexic distortions were generated using three levels:

| Folder         | Distortion Level | Description                         |
| -------------- | ---------------: | ----------------------------------- |
| `dyslexic/25/` |              25% | Low probability of letter swapping. |
| `dyslexic/50/` |              50% | Moderate dyslexic-style distortion. |
| `dyslexic/75/` |              75% | High dyslexic-style distortion.     |

Each sentence-level subset contains 5,030 images:

| Subset         | Number of Images |
| -------------- | ---------------: |
| `normal/`      |            5,030 |
| `dyslexic/25/` |            5,030 |
| `dyslexic/50/` |            5,030 |
| `dyslexic/75/` |            5,030 |

Total sentence-level generated images: **20,120**.

### Data Generation Script

The script generates complete sentence-level handwriting samples using a handwriting-style font. It creates both normal handwriting images and distorted handwriting images by applying character-level substitutions that simulate common visual confusion patterns, such as:

- `b ↔ d`
- `p ↔ q`
- `m ↔ w`
- `n ↔ u`
- `i ↔ l`
- `s ↔ z`

The generated images are saved in organized folders according to the type and distortion level:

````text
generated_data/
│
├── normal/
│   ├── 001.png
│   ├── 002.png
│   └── ...
│
└── dyslexic/
    ├── 25/
    ├── 50/
    └── 75/
---

### Eye-Tracking Dataset

The eye-tracking branch uses raw gaze recordings collected while subjects performed a controlled reading task.

The uploaded archive follows this structure:

```text
Recording Data/
├── 111GM3/
│   └── A1R.txt
├── 111JA2/
│   └── A1R.txt
├── 111RP1/
│   └── A1R.txt
├── ...
└── Subject codes.txt
````

Each subject folder contains one file:

```text
A1R.txt
```

Each `A1R.txt` file is a tab-delimited time-series file with the following columns:

| Column | Description                           |
| ------ | ------------------------------------- |
| `T`    | Timestamp in milliseconds.            |
| `LX`   | Left-eye horizontal gaze coordinate.  |
| `LY`   | Left-eye vertical gaze coordinate.    |
| `RX`   | Right-eye horizontal gaze coordinate. |
| `RY`   | Right-eye vertical gaze coordinate.   |

The subject-code convention is:

| Final Digit | Reading Group                | Gender |
| ----------: | ---------------------------- | ------ |
|         `1` | Reading-disabled / High-risk | Male   |
|         `2` | Reading-disabled / High-risk | Female |
|         `3` | Control / Low-risk           | Male   |
|         `4` | Control / Low-risk           | Female |

The uploaded eye-tracking archive contains **185 subjects**. The eye-tracking feature-engineering notebooks extract **168 subject-level features**, grouped into fixation, saccadic, progressive, and regressive eye-movement descriptors.

---

## Methodology

### Handwriting-Based Models

The handwriting pipeline includes two levels of analysis.

#### Character-Level Models

Character-level models classify handwritten characters into handwriting-related categories such as normal, reversal, and corrected. The implemented models include:

- LeNet-5-based CNN
- ConvNeXt-Tiny
- MobileNetV3-Small

Character-level preprocessing includes image resizing, grayscale conversion where required, normalization, augmentation, and class-label encoding.

#### Sentence-Level Models

Sentence-level models classify full handwriting sentence images into:

- `Normal`
- `Dyslexic`

The implemented sentence-level models include:

- AlexNet
- ResNet-18
- DenseNet-121
- EfficientNetB3
- MobileNetV3-Small

The thesis also proposes a dual-path handwriting architecture:

1. **Sentence stream:** DenseNet-121 processes the complete sentence image and extracts global structural features such as spacing, alignment, and sentence-level irregularity.
2. **Character stream:** MobileNetV3-Small processes segmented characters and extracts local features such as shape distortion, reversed letters, and fine-grained stroke irregularities.
3. **Fusion stage:** The sentence-level and character-level predictions are combined to produce the final dyslexia-risk prediction.

---

### Eye-Tracking-Based Models

The eye-tracking pipeline has two main branches.

#### 1. Engineered Feature-Based Machine Learning

Raw gaze signals are converted into subject-level descriptors using fixation and saccade analysis. The extracted features include:

- Fixation duration statistics
- Fixation frequency
- Spatial dispersion
- Saccade amplitude
- Saccade velocity
- Progressive movement features
- Regressive movement features
- Vergence-related descriptors

The classical machine learning models include:

- Support Vector Machine with Recursive Feature Elimination
- Logistic Regression with RFE
- XGBoost
- Random Forest

#### 2. Sequence-Based Deep Learning

The raw gaze coordinates are also modeled directly as temporal sequences using:

- LSTM
- BiLSTM
- CNN-LSTM

Each subject recording is transformed into a fixed-length sequence using padding or truncation. The sequence input consists of the four gaze-coordinate channels:

```text
LX, LY, RX, RY
```

---

## Experimental Results

### Handwriting Results

| Model             | Input Level          | Accuracy | Precision | Recall | F1-score |
| ----------------- | -------------------- | -------: | --------: | -----: | -------: |
| LeNet-5           | Character            |   86.58% |    85.45% | 84.90% |   85.17% |
| ConvNeXt-Tiny     | Character            |   82.26% |    82.24% | 82.26% |   82.23% |
| MobileNetV3-Small | Character            |   98.88% |    98.72% | 98.79% |   98.75% |
| DenseNet-121      | Sentence             |   99.80% |    99.80% | 99.80% |   99.80% |
| ResNet-18         | Sentence             |   98.26% |    98.50% | 98.50% |   98.00% |
| EfficientNetB3    | Sentence             |   97.55% |    98.00% | 98.00% |   98.00% |
| AlexNet           | Sentence             |   91.05% |    92.50% | 91.00% |   91.00% |
| Fusion Model      | Sentence + Character |   99.93% |    99.93% | 99.93% |   99.93% |

The fusion model achieved the best handwriting performance by combining global sentence-level structure with local character-level features.

### Eye-Tracking Results

| Model Type     | Model               | Accuracy | Sensitivity | Specificity |
| -------------- | ------------------- | -------: | ----------: | ----------: |
| Deep Learning  | LSTM                |   0.8929 |      0.8571 |      0.8571 |
| Deep Learning  | BiLSTM              |   0.8929 |      0.8929 |      0.8927 |
| Deep Learning  | CNN-LSTM            |   0.7857 |      0.7857 |      0.7846 |
| Traditional ML | SVM, C=10           |   0.8955 |      0.9027 |      0.8876 |
| Traditional ML | Logistic Regression |   0.8895 |      0.9007 |      0.8773 |
| Traditional ML | XGBoost             |   0.8618 |      0.8470 |      0.8775 |
| Traditional ML | Random Forest       |   0.8452 |      0.8197 |      0.8736 |

For the eye-tracking experiments, the SVM model with `C=10` achieved the highest overall accuracy and sensitivity among the tested models, while BiLSTM was the strongest end-to-end sequence-based deep learning model.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/hagargamaz-del/Multimodal-Dyslexia-Risk-Detection-Using-Handwriting-and-Eye-Tracking-Data.git
cd <Multimodal-Dyslexia-Risk-Detection-Using-Handwriting-and-Eye-Tracking-Data>
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

For Windows:

```bash
venv\Scripts\activate
```

For Linux/macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Recommended `requirements.txt`:

```text
numpy
pandas
matplotlib
scikit-learn
opencv-python
Pillow
torch
torchvision
tensorflow
xgboost
jupyter
seaborn
```

---

## How to Run

### 1. Run the handwriting notebooks

Place the handwriting dataset under:

```text
data/handwriting/
```

Then open the required notebook:

```bash
jupyter notebook notebooks/handwriting/DenseNet_final.ipynb
```

or:

```bash
jupyter notebook notebooks/handwriting/Fuision.ipynb
```

Update the dataset path inside the notebook if needed.

### 2. Run the eye-tracking notebooks

Place `RecordingData.zip` under:

```text
data/eye_tracking/RecordingData.zip
```

Then run:

```bash
jupyter notebook notebooks/eye_tracking/eye-tracking-sequential-models.ipynb
```

or one of the classical ML notebooks:

```bash
jupyter notebook notebooks/eye_tracking/ET_svmc10.ipynb
```

The feature-engineering notebooks can generate processed feature files such as:

```text
eye_features_168.csv
eye_features_with_labels.csv
```

---

## Recommended GitHub Data Handling

Because datasets and trained model checkpoints can become large, it is recommended to avoid committing unnecessary generated files directly to GitHub.

Suggested `.gitignore`:

```gitignore
# Python
__pycache__/
*.pyc
.venv/
venv/

# Jupyter
.ipynb_checkpoints/

# Datasets and generated outputs
/data/processed/
/data/generated/
*.csv
*.zip

# Model checkpoints
*.pth
*.pt
*.h5
*.keras
*.ckpt
/models/saved_checkpoints/

# OS files
.DS_Store
Thumbs.db
```

If you want to include the dataset in the repository, consider using **Git LFS** for large files:

```bash
git lfs install
git lfs track "*.zip"
git lfs track "*.pth"
git add .gitattributes
```

For privacy and ethics, only upload datasets that are anonymized and legally permitted to be shared.

---

## Future Work

Possible extensions include:

- Building a web or mobile application for screening support.
- Adding explainability methods such as Grad-CAM, SHAP, or LIME.
- Validating the models on larger and more diverse real-world datasets.
- Integrating audio, EEG, or additional reading-behavior modalities.
- Improving multimodal fusion between handwriting and eye-tracking predictions.
- Deploying lightweight models on mobile or low-resource school devices.

---

## Team and Supervision

This project was submitted as part of the Bachelor of Science graduation requirements at the Egypt-Japan University of Science and Technology, Faculty of Engineering, School of Electronics, Communications and Computer Engineering, Computer Science and Engineering Department.

**Project title:** Multimodal Frameworks for Dyslexia Risk Detection Using Handwriting and Eye-Tracking Data

**Supervisor:** Dr. Hossam Kassem

**Team members:**

- Hager Tawfik
- Shahd Mohamed
- Yassin Mamdouh
- Moustafa Rezk
- Ezz Eldin Saraya
- Ahmed Medhat

---

## Disclaimer

This repository is a research prototype for dyslexia risk screening. The results should be interpreted as experimental machine learning outcomes, not as clinical diagnosis. Any real-world use must involve domain experts, ethical review, privacy safeguards, and validation on representative populations.
