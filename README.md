# Industrial Air Compressor MLOps - Set 08

End-to-end MLOps project for predicting unscheduled compressor stops.

## Run

```powershell
.\venv\Scripts\python.exe generate_data.py
.\venv\Scripts\python.exe train.py
.\venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000
```

## Workflow

```powershell
.\venv\Scripts\python.exe workflow.py
```

## Batch prediction

```powershell
.\venv\Scripts\python.exe predict.py --input data/splits/v1_test.csv --output reports/predictions.csv
```

The test, validation, and locked-test splits are stored under `data/splits`.

## PDF report

```powershell
.\venv\Scripts\python.exe generate_report.py
```
