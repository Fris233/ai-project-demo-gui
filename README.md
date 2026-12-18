## Terminal 1 — Backend (run from `ai-project-demo/`)

```bash
# Linux / macOS
cd backend
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install fastapi uvicorn pandas numpy matplotlib seaborn joblib "scikit-learn==1.8.0" xgboost python-multipart
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
uvicorn main:app --reload --port 8000
```

```powershell
# Windows 
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install fastapi uvicorn pandas numpy matplotlib seaborn joblib "scikit-learn==1.8.0" xgboost python-multipart
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
uvicorn main:app --reload --port 8000
```

## Terminal 2 — Frontend (run from `ai-project-demo/`)

```bash
npm install
node server.js
```
