# Explainable AI Network Intrusion Detection System

## Project objective
Build a professional dashboard for an Explainable AI-based Network Intrusion Detection System (NIDS).

The system uses an existing LightGBM classifier to classify network flow records and SHAP to explain individual predictions.

## Existing machine learning system
- Model: LightGBM external-augmented classifier
- Dataset: CICIDS2017
- Input features: 77
- Output classes: 15
- Model file: external_augmented.joblib
- Feature names and order: feature_names.json
- Class names: class_names.json
- Feature descriptions: feature_descriptions.json
- Evaluation results: model_metrics.json

## Dashboard requirements

1. Overview dashboard
   - Total flows processed
   - Benign and malicious flow counts
   - Attack distribution
   - Traffic volume over time
   - Recent alerts

2. Live traffic simulator
   - Replay records from demo_flows.csv
   - Process records continuously through the existing model
   - Display predictions as they arrive
   - Start, pause and stop controls
   - Live event table

3. Traffic explorer
   - Search and filter flow records
   - Filter by predicted class and confidence
   - View individual flow details

4. Explainability
   - SHAP explanations for selected flows
   - Positive and negative feature contributions where supported
   - Readable feature names and descriptions
   - Do not interpret SHAP magnitude as probability change

5. Dataset and analytics
   - Traffic and class distribution
   - Display actual evaluation metrics from model_metrics.json
   - Do not invent metrics

6. CSV upload
   - Accept CSV files containing the 77 model features
   - Validate columns and data types
   - Never pass Label into the classifier
   - Provide batch predictions and downloadable results

## Technology stack

Frontend:
- React
- TypeScript
- Vite
- Tailwind CSS
- Apache ECharts

Backend:
- Python
- FastAPI
- LightGBM
- SHAP
- WebSockets
- SQLite

## Important technical constraints

- Use the supplied existing model. Do not retrain or replace it.
- Preserve the exact 77 input features and their order.
- Never pass the Label column to the model.
- Map numeric predictions to the supplied class names.
- Use actual model probabilities for confidence.
- Run SHAP on demand for selected flows.
- The simulator replays CICIDS2017 flow records. It is NOT actual live packet capture.
- Only calculate evaluation metrics when ground-truth labels are available.
- Do not claim independent CSE-CIC-IDS2018 generalization.
- Do not claim that synthetic augmentation improved the classifier.

## Development process

Work in these phases:

Phase 1: Inspect files and verify model loading and prediction.

Phase 2: Build and test the FastAPI prediction backend.

Phase 3: Implement SHAP explanations.

Phase 4: Implement traffic simulation and WebSocket updates.

Phase 5: Build the React frontend.

Phase 6: Integrate frontend and backend.

Phase 7: Test the complete application.

After each phase:
- Explain what was created.
- Give exact terminal commands.
- Test the functionality.
- Wait for my confirmation before proceeding.

Do not generate the entire application in one uncontrolled step.
Start with Phase 1. Verify the model before building the frontend.