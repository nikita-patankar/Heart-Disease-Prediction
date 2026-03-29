# ❤️ Heart Disease Prediction App

A machine learning web app built with **Streamlit** and **Random Forest** to predict heart disease risk.

---

## 📁 Project Structure

```
heart-disease-prediction/
│
├── heart.csv                         ← Dataset (place here)
├── app.py                            ← Streamlit web app
├── HEART_DISEASE_PREDICTION_FIXED.ipynb  ← Jupyter analysis notebook
├── requirements.txt                  ← Python dependencies
└── heart_disease_model.pkl           ← Saved model (auto-generated)
```

---

## 🚀 Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the app (make sure heart.csv is in the same folder)
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

---

## ☁️ Deploy to Streamlit Cloud (Free)

1. Push this folder to a **GitHub repository**
2. Go to [https://streamlit.io/cloud](https://streamlit.io/cloud)
3. Sign in with GitHub → **New app**
4. Select your repo, branch, and `app.py` as the main file
5. Click **Deploy** — live in ~2 minutes!

> ⚠️ Make sure `heart.csv` is committed to the repo so the app can train the model on first launch.

---

## 🧠 Model Details

| Algorithm       | Accuracy |
|----------------|----------|
| Random Forest   | ~87%     |
| Logistic Reg.   | ~85%     |
| SVM             | ~85%     |
| Decision Tree   | ~79%     |
| KNN             | ~74%     |

**Best model: Random Forest** — used in the deployment app.

---

## 📊 Dataset

- **Source:** [Kaggle — Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
- **Rows:** 918 patients
- **Features:** Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope
- **Target:** `HeartDisease` (0 = No, 1 = Yes)

---

## ⚠️ Disclaimer

This tool is for **educational purposes only** and is not a substitute for professional medical advice.
