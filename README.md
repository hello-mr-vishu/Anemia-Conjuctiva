# 👁️ Conjunctiva Anemia Detection

A machine learning-powered web application that detects anemia rapidly by analyzing close-up images of the conjunctiva (the inside of the lower eyelid). Built with **Streamlit** and **TensorFlow**.

## 🚀 Features
- **Rapid Analysis:** Uses a deep learning model (`best_anemia_model.h5`) to analyze the uploaded image.
- **User-Friendly Interface:** Built with Streamlit for a clean and simple UI.
- **Confidence Scoring:** Outputs the model's confidence in its classification (Anemic vs. Non-Anemic).

## Dataset

The dataset used for this project is sourced from Kaggle and can be found [here](https://www.kaggle.com/datasets/t2obd1a1253kmit/clean-augmented-anemia-dataset). The dataset consists of augmented images of the conjunctiva, labeled as anemic or non-anemic.

## 📊 Model Evaluation & Architecture

### Model Architecture
The custom CNN architecture used to train the top-performing model:
![CNN Architecture](Assets/architecture_CNN.jpg)

### Confusion Matrix
The confusion matrix showing the performance of the model on the validation set:
![Confusion Matrix](Assets/confusion_matrix.png)

### ROC Curve
The Receiver Operating Characteristic (ROC) curve demonstrating the model's diagnostic ability:
![ROC Curve](Assets/roc_curve.png)


## 🛠️ Requirements & Setup
This project uses `uv` for dependency management. The main dependencies are:
- `streamlit`
- `tensorflow`
- `numpy`
- `pillow`

### Installation
Make sure you have `uv` installed. Then set up the environment and install dependencies:
```bash
uv sync
```
Or, if you are adding them manually:
```bash
uv add streamlit tensorflow numpy pillow
```

## 🎮 How to Run
To run the Streamlit application locally, run the following command from the project root:
```bash
uv run streamlit run app.py
```
This will start a local server, and you can access the application in your browser at `http://localhost:8501`.

## ⚠️ Disclaimer
**This tool is for educational and demonstrative purposes only.** It should not replace professional medical advice. Always consult a healthcare professional for clinical verification.