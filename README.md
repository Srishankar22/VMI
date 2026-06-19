# AgenSentra — VMI Attack Detection System

Final Year Project (FYP) — Visual Memory Injection (VMI) attack detection using a multimodal LLM pipeline and machine learning classifier.

---

## Project Structure

```
VMI/
├── frontend/
│   ├── index.html        # Main app (analyze, history, home tabs)
│   ├── auth.html         # Login / signup page
│   └── assets/
│       └── logo.png
├── backend/
│   ├── backend.py        # Flask API server (port 5001)
│   ├── modal_inference.py # Qwen2.5-VL-7B inference on Modal GPU
│   ├── requirements.txt
│   └── model/
│       ├── rf_model_final.pkl
│       ├── scaler_final.pkl
│       └── feature_names.pkl
└── logs/
    ├── backend.log
    └── http_server.log
```

---

## Setup (after git clone)

### 1. Create and activate virtual environment

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Authenticate with Modal (one-time)

```bash
modal setup
```

---

## Running the Project

### Step 1 — Deploy inference to Modal GPU
Only needed on first run or when `modal_inference.py` changes.

```bash
cd backend
source .venv/bin/activate
modal deploy modal_inference.py
```

### Step 2 — Start the Flask backend

```bash
cd backend
source .venv/bin/activate
python3 backend.py
```

Backend runs at `http://127.0.0.1:5001`

### Step 3 — Serve the frontend

Open `frontend/index.html` with VS Code Live Server (right-click → Open with Live Server).

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript, Supabase JS v2 |
| Auth & Database | Supabase (email/password auth, PostgreSQL) |
| Backend | Python, Flask |
| Inference | Qwen2.5-VL-7B-Instruct on Modal (A100 GPU) |
| Classifier | Sentence-BERT embeddings + Random Forest |
