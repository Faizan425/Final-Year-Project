# BWDF DMA 3 Forecasting Project

## Setup
1. Create a virtual environment: `python -m venv venv`
2. Activate: `venv\Scripts\activate` (Windows)
3. Install dependencies: `pip install -r requirements.txt`

## Workflow

Step 1:
Ensure raw files are in `data/raw/`:
- `InflowData.xlsx`
- `WeatherData.xlsx`

Step 2:
Run preprocessing:
```
python scripts/preprocess_bwdf_dma3.py
```

Step 3:
Run data audit:
```
python scripts/audit_data.py
```

Step 4:
Train models (You can set `quick_mode: true` in `configs/experiment.yaml` for a fast dry run):
```
python scripts/train_all.py
```

Step 5:
Evaluate:
```
python scripts/evaluate_all.py
```

Step 6:
Generate journal assets:
```
python scripts/generate_journal_assets.py
```

Step 7:
Start API:
```
uvicorn src.api.main:app --reload
```

Step 8:
Start UI (requires Node.js):
```
cd frontend
npm install
npm run dev
```
