<div align="center">

# ✍️ Handwritten Digit Recognition

### Draw a digit. A CNN reads it in milliseconds.

<a href="https://codealpha-handwritten-character-recognition.streamlit.app/">
  <img src="screenshots/app_draw_prediction.png" alt="App demo: a hand-drawn 2 recognized with 100% confidence" width="900">
</a>

<br><br>

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://codealpha-handwritten-character-recognition.streamlit.app/)

![Accuracy](https://img.shields.io/badge/Test%20accuracy-99.31%25-A78BFA?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

**[🚀 Try the live app](https://codealpha-handwritten-character-recognition.streamlit.app/)** · **[📊 Results](#-results)** · **[⚙️ Run locally](#-run-locally)**

</div>

---

## 🎬 Demo video

▶️ **[Watch the full demo (1 min 48)](video/hand_written_music.mp4)**: drawing digits live on the deployed app.

## 📸 Screenshots

<table>
  <tr>
    <td align="center" width="50%">
      <img src="screenshots/app_home.png" alt="Home screen with drawing canvas"><br>
      <b>🏠 Home</b> · draw on the canvas
    </td>
    <td align="center" width="50%">
      <img src="screenshots/app_samples.png" alt="Samples mode predicting a 0"><br>
      <b>🖼️ Samples</b> · test on real MNIST images
    </td>
  </tr>
</table>

## ✨ Features

| | |
|---|---|
| 🖌️ **Draw** | Sketch a digit with your mouse or finger, prediction updates live |
| 📤 **Upload** | Drop any PNG/JPG of a handwritten digit |
| 🖼️ **Samples** | One click on built-in MNIST samples |
| 🎯 **Top-3 + confidence** | Confidence ring, top-3 guesses and full probability chart |
| 👁️ **What the network sees** | View the 28×28 image actually fed to the model |

---

## 🧠 Model

A compact CNN trained on **MNIST** (60,000 train / 10,000 test, 28×28 grayscale).

```text
Input (28×28×1)
  → Conv2D(32, 3×3, ReLU) → MaxPool(2×2)
  → Conv2D(64, 3×3, ReLU) → MaxPool(2×2)
  → Conv2D(64, 3×3, ReLU)
  → Flatten
  → Dense(128, ReLU) → Dropout(0.5)
  → Dense(10, Softmax)
```

**130,890 parameters (~511 KB)**, trained in about 5 minutes on CPU (10 epochs).

---

## 📊 Results

<div align="center">

| 🎯 Accuracy | 📐 Precision | 🔁 Recall | ⚖️ F1-score |
|:---:|:---:|:---:|:---:|
| **99.31 %** | 0.9931 | 0.9931 | 0.9931 |

</div>

Only **~69 errors on 10,000 test images**, and no digit scores below 98.8 % F1.

<details>
<summary><b>Per-class performance</b> (click to expand)</summary>

| Digit | Precision | Recall | F1-score |
|:---:|:---:|:---:|:---:|
| 0 | 0.9939 | 0.9990 | 0.9964 |
| 1 | 0.9939 | 0.9982 | 0.9960 |
| 2 | 0.9913 | 0.9913 | 0.9913 |
| 3 | 0.9911 | 0.9960 | 0.9936 |
| 4 | 0.9949 | 0.9908 | 0.9929 |
| 5 | 0.9899 | 0.9933 | 0.9916 |
| 6 | 0.9969 | 0.9916 | 0.9942 |
| 7 | 0.9922 | 0.9854 | 0.9888 |
| 8 | 0.9979 | 0.9928 | 0.9954 |
| 9 | 0.9891 | 0.9921 | 0.9906 |

</details>

<table>
  <tr>
    <td align="center"><img src="results/training_curves.png" alt="Training curves"><br><b>Training curves</b></td>
    <td align="center"><img src="results/confusion_matrix.png" alt="Confusion matrix"><br><b>Confusion matrix</b></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><img src="results/roc_curves.png" alt="ROC curves" width="60%"><br><b>ROC curves</b></td>
  </tr>
</table>

---

## ⚙️ Run locally

```bash
# 1. Clone and set up
git clone https://github.com/Sawadogo-cmk/CodeAlpha_HandwrittenCharacterRecognition.git
cd CodeAlpha_HandwrittenCharacterRecognition
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

# 2. Launch the app
streamlit run app/streamlit_app.py
```

<details>
<summary><b>Train, evaluate and predict from the command line</b></summary>

```bash
cd src
python train.py                                   # → models/cnn_mnist.h5 + training curves
python evaluate.py                                # → metrics, confusion matrix, ROC in results/
python predict.py --image ../samples/digit_7_0.png
```

</details>

---

## 🗂 Project structure

```text
├── .streamlit/config.toml        # app theme
├── app/
│   └── streamlit_app.py          # interactive web app
├── src/
│   ├── preprocess.py             # data loading & normalization
│   ├── train.py                  # model build + training
│   ├── evaluate.py               # metrics + plots
│   ├── predict.py                # CLI single-image inference
│   └── export_sample.py          # export MNIST samples as PNG
├── models/cnn_mnist.h5           # trained model (511 KB)
├── results/                      # metrics, confusion matrix, ROC, curves
├── samples/                      # sample images for testing
├── screenshots/                  # app screenshots for this README
└── requirements.txt
```

---

## 🔮 Next steps

- 🔤 Extend to **EMNIST** (letters a–z, A–Z)
- 📝 Full-word recognition with **CRNN + CTC loss**
- 🔄 Data augmentation (rotation, shift, zoom) for real-world robustness

---

<div align="center">

**Made by Sawadogo Noé** · CodeAlpha Machine Learning Internship (Nov 10 – Dec 10, 2026)

⭐ If you like this project, give it a star!

</div>
