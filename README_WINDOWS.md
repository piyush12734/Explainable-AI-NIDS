# NIDS Dashboard — Windows setup

## Requirements
- Python 3.11+ (use the Python version with which the backend dependencies are installed)
- Node.js 18+ and npm

## Start the backend
Open PowerShell in the extracted project root:

```powershell
cd .\backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Keep this terminal open. The backend loads the trusted model from the sibling `artifacts` folder. No model retraining is performed.

## Start the frontend
Open a second PowerShell window:

```powershell
cd .\frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally http://localhost:5173).

## Notes
- The CSV inspector accepts CSVs containing all 77 required feature columns, up to 500 rows. A `Label` column is ignored by inference.
- Traffic replay is a simulation over `artifacts/demo_flows.csv`; it is not live packet capture.
- Evaluation metrics shown in the dashboard are from the supplied CICIDS2017 test evaluation. They do not prove generalization to other networks.
- Keep the supplied `artifacts` directory alongside `backend` and `frontend`.

## Replay a new CSV dataset

Use the dashboard Traffic replay panel to load a compatible 77-feature CSV. The optional `Label` column is ignored. Files are limited to 50 MB and 100,000 rows; numeric feature values are required. Select the uploaded dataset and start replay. The CSV is held in backend memory and cleared on backend restart. This is a CSV simulation, not live packet capture.


## Dataset adapters (CSV prediction and replay)

The backend now includes a conservative dataset adapter. It recognizes exact CICIDS2017/CICFlowMeter columns and a set of equivalent CICFlowMeter aliases commonly found in CICIDS2018 exports. It reorders mapped columns into the model's original 77-feature order. It never fills a missing model feature with a guessed value.

For ambiguous but genuinely equivalent headers, the upload form accepts an optional JSON mapping in the format `{"source column":"Exact Model Feature"}`. For example: `{"Dst Port":"Destination Port"}`. Use mappings only when feature definitions and units are equivalent.

`POST /api/datasets/inspect` accepts a CSV multipart upload and returns detected dataset type, compatibility, mapped features and missing features without running predictions.

UNSW-NB15 is detected explicitly, but its feature definitions are not interchangeable with CICFlowMeter's 77 features. It is therefore reported as incompatible with this already-trained model unless the source is independently transformed into equivalent flow measurements. The adapter does not fabricate those values. A genuinely different feature schema requires a separately trained/validated model or packet-level feature extraction with a compatible CICFlowMeter pipeline.

The model artifact, class order, 77-feature order, and existing `artifacts/demo_flows.csv` are unchanged.
