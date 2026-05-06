# 🎓 Student Performance Assistant

> A Streamlit web app that predicts student marks from study habits, compares 4 ML models, and answers college queries via a hybrid TF-IDF + GPT-4o chatbot.

**Authors:** Nitish Matta (24UEC217) & Jash Chirag Monani (24UEC206)  
**Institution:** LNMIIT, Jaipur

---

## ✨ Features

| Feature | Description |
|---|---|
| 📊 **Performance Predictor** | Enter study hours, sleep & attendance → get predicted marks (0–100) |
| 📋 **Improvement Plan** | Auto-generated personalized advice based on predicted score |
| 💬 **Hybrid Chatbot** | TF-IDF for FAQs, falls back to GPT-4o for unknown queries |
| 🧪 **ML Model Comparison** | R², MAE, RMSE comparison of 4 models via 5-Fold Cross Validation |
| 🎙️ **Voice Module** | `voice.py` — speech input/output support (optional) |

---

## 🧠 ML Models Compared

| Model | R² Score | MAE | RMSE |
|---|---|---|---|
| **Linear Regression** ✅ | 0.900 | 4.29 | 5.47 |
| Gradient Boosting | 0.861 | 5.16 | 6.43 |
| Random Forest | 0.854 | 5.45 | 6.64 |
| SVR | 0.853 | 5.17 | 6.70 |

> Best model (Linear Regression) is auto-selected to power predictions.

---

## 🗂️ Project Structure

```
student-assistant/
├── app.py               # Streamlit UI — main entry point
├── model.py             # ML training, prediction, plotting
├── chatbot.py           # TF-IDF FAQ chatbot
├── ai_response.py       # GPT-4o fallback (OpenAI API)
├── voice.py             # Speech recognition & TTS (optional)
├── model.pkl            # Pre-trained best model
├── model_results.json   # Pre-computed model comparison results
├── data.csv             # 200 student records (Hours, Sleep, Attendance, Marks)
├── data.json            # FAQ Q&A pairs for chatbot
└── requirements.txt
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/student-performance-assistant.git
cd student-performance-assistant
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your OpenAI API key

Open `ai_response.py` and replace the placeholder:

```python
client = OpenAI(api_key="YOUR_OPENAI_API_KEY_HERE")
```

> **Don't have a key?** The app still works — the chatbot uses TF-IDF for FAQ questions and shows a friendly error for unknown queries.

### 4. Run the app

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 How Prediction Works

1. User inputs: **Study Hours**, **Sleep Hours**, **Attendance %**
2. Pre-trained **Linear Regression** model predicts marks out of 100
3. App displays personalized improvement plan based on score band:
   - 🌟 80+ → Excellence strategies
   - 👍 60–79 → Improvement roadmap
   - ⚠️ 40–59 → Action plan
   - ❗ Below 40 → Emergency recovery plan

---

## 💬 Chatbot Architecture

```
User Input
    │
    ▼
TF-IDF Cosine Similarity  ──(similarity ≥ 0.3)──► FAQ Answer
    │
    └──(similarity < 0.3)──► GPT-4o (OpenAI API) ──► AI Answer
```

---

## 🔧 Tech Stack

`Python` · `Streamlit` · `scikit-learn` · `pandas` · `matplotlib` · `OpenAI API` · `SpeechRecognition` · `pyttsx3`

---

## 📄 License

Open-source under the [MIT License](LICENSE).
