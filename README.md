# 🚗 Car Price Predictor — Deployment Guide

Built from your Jupyter notebook. R² = 0.986, MAE ≈ ₹38,332.

---

## 📁 Project Structure

```
car_price_app/
├── train_and_save.py    ← Run ONCE to generate model files
├── predict.py           ← Core prediction logic (shared)
├── api.py               ← FastAPI REST backend
├── app.py               ← Streamlit chat UI + Claude LLM
├── requirements.txt
├── used_car_price.csv   ← Your dataset (put it here)
└── models/              ← Auto-created after training
    ├── car_price_model.pkl
    ├── model_columns.pkl
    └── brand_freq.pkl
```

---

## ⚡ Step-by-Step Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Copy your CSV into the folder
```bash
cp /path/to/used_car_price.csv ./
```

### 3. Train and save the model
```bash
python train_and_save.py
# Expected output:
# MAE : ₹38,332
# RMSE: ₹48,161
# R²  : 0.9862
# ✅  Saved model artefacts to models/
```

### 4a. Run the Streamlit Chat App (recommended)
```bash
export ANTHROPIC_API_KEY=sk-ant-YOUR_KEY_HERE
streamlit run app.py
# Opens at http://localhost:8501
```

### 4b. Run the FastAPI backend only
```bash
uvicorn api:app --reload
# API docs at http://localhost:8000/docs
# Test: POST http://localhost:8000/predict
```

---

## 🤖 LLM Chat — Example Conversations

**Natural language prediction:**
> "What's the price of a 2019 Hyundai, 45,000 km, petrol, manual, first owner in Hyderabad?"

**Comparison:**
> "Compare BMW vs Mercedes resale value"

**Advice:**
> "Should I buy a diesel or petrol car for resale?"

**Follow-up:**
> "Why does a lower km_driven increase the price so much?"

---

## 🌐 Deploy to Hugging Face Spaces (free, fastest)

1. Create account at [huggingface.co](https://huggingface.co)
2. New Space → Streamlit → name it `car-price-predictor`
3. Upload: `app.py`, `predict.py`, `requirements.txt`, `models/` folder
4. Add secret: Settings → Variables → `ANTHROPIC_API_KEY`
5. App goes live at `https://huggingface.co/spaces/YOUR_NAME/car-price-predictor`

> ⚠️ Do NOT upload `used_car_price.csv` to HuggingFace — only the trained `models/` folder.

---

## ☁️ Deploy FastAPI to Render (free tier)

1. Push code to GitHub
2. New Web Service on [render.com](https://render.com)
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn api:app --host 0.0.0.0 --port $PORT`
5. Add environment variable: `ANTHROPIC_API_KEY`

---

## 🐳 Docker (optional, for AWS/GCP)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build & run:
```bash
docker build -t car-price-api .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... car-price-api
```

---

## 🔑 Get Anthropic API Key

1. Go to [console.anthropic.com](https://console.anthropic.com)
2. API Keys → Create Key
3. Free tier gives $5 credits — enough for hundreds of predictions

---

## 📊 Model Details

| Metric | Value |
|--------|-------|
| Algorithm | Linear Regression |
| R² Score | 0.9862 |
| MAE | ₹38,332 |
| RMSE | ₹48,161 |
| Dataset size | 1,200 cars |
| Features used | car_age, km_driven, brand_encoded, fuel_type, transmission, owner_type, engine_cc, mileage_kmpl, seats + one-hot encoded categoricals |

---

## 💡 Future Improvements

- [ ] Add Random Forest / XGBoost (likely higher accuracy)
- [ ] Add price trend over time using RAG from CarDekho
- [ ] Multi-turn comparison mode ("BMW vs Mercedes for resale?")
- [ ] Deploy as WhatsApp bot using Twilio
