import csv
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"


def metric_table(metrics: dict, include_matrix: bool = True) -> list:
    rows = [["Dataset/model", "Macro F1", "Precision", "Recall", "Accuracy", "Confusion matrix"]]
    for label, item in metrics.items():
        matrix = item.get("confusion_matrix", [])
        matrix_text = str(matrix) if include_matrix else "-"
        rows.append([
            label,
            f"{item['macro_f1']:.4f}",
            f"{item['precision']:.4f}",
            f"{item['recall']:.4f}",
            f"{item['accuracy']:.4f}",
            matrix_text,
        ])
    table = Table(rows, colWidths=[35 * mm, 20 * mm, 22 * mm, 18 * mm, 20 * mm, 42 * mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183B56")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C6D1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6F8")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return [table]


def add_page_number(canvas, document):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#52616B"))
    canvas.drawString(18 * mm, 12 * mm, "Industrial Compressor MLOps | Set 08")
    canvas.drawRightString(192 * mm, 12 * mm, f"Page {document.page}")
    canvas.restoreState()


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    validation = json.loads((REPORTS / "validation_metrics.json").read_text(encoding="utf-8"))
    test = json.loads((REPORTS / "test_metrics.json").read_text(encoding="utf-8"))
    predictions_path = REPORTS / "predictions.csv"
    prediction_preview = []
    if predictions_path.exists():
        with predictions_path.open(newline="", encoding="utf-8") as file:
            prediction_preview = list(csv.DictReader(file))[:8]

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=22, leading=27, textColor=colors.HexColor("#183B56"),
        alignment=TA_CENTER, spaceAfter=12,
    ))
    styles.add(ParagraphStyle(
        name="Section", parent=styles["Heading2"], fontSize=14,
        leading=18, textColor=colors.HexColor("#087E8B"), spaceBefore=10, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="BodySmall", parent=styles["BodyText"], fontSize=9, leading=13, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="CodeBlock", parent=styles["Code"], fontName="Courier",
        fontSize=8, leading=11, leftIndent=8, rightIndent=8,
        backColor=colors.HexColor("#F1F4F7"), borderPadding=7, spaceAfter=8,
    ))

    document = SimpleDocTemplate(
        str(REPORTS / "set08_report.pdf"),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=20 * mm,
        title="Industrial Compressor MLOps Project Guide and Results",
        author="Set 08 MLOps Project",
    )
    story = [
        Spacer(1, 18 * mm),
        Paragraph("Industrial Air Compressor", styles["CoverTitle"]),
        Paragraph("MLOps Project Guide and Execution Results", styles["CoverTitle"]),
        Spacer(1, 6 * mm),
        Paragraph(
            "Set 08: predict whether an industrial compressor requires an unscheduled "
            "stop during its next shift. This guide describes the project workflow, "
            "how to run it locally, API usage, batch prediction, and measured model results.",
            styles["BodySmall"],
        ),
        Paragraph("Project overview", styles["Section"]),
        Paragraph(
            "<b>Task:</b> binary classification of unscheduled stop risk. "
            "<b>Selected model:</b> Logistic Regression with engineered features "
            "(logistic_derived). <b>Feature transformations:</b> reusable engineered "
            "features plus a training-fitted StandardScaler. Data V1 has 800 records "
            "and V2 has 400 records; each is split into 60% train, 20% validation, "
            "and 20% locked test with seed 21.",
            styles["BodySmall"],
        ),
        Paragraph("Architecture", styles["Section"]),
        Paragraph(
            "Synthetic generator → raw versioned CSVs → deterministic train/validation/"
            "test splits → shared feature transformation → model comparison and MLflow "
            "tracking → frozen model artifact → FastAPI and CSV batch prediction. "
            "The Prefect flow runs data generation followed by model training.",
            styles["BodySmall"],
        ),
        Paragraph("Included deliverables", styles["Section"]),
        Paragraph(
            "<b>Code:</b> generate_data.py, features.py, train.py, workflow.py, app.py, "
            "predict.py, tests/test_app.py. <b>Data:</b> data/v1_raw.csv, data/v2_raw.csv, "
            "and data/splits/. <b>Model:</b> models/final_pipeline.joblib. "
            "<b>Tracking:</b> mlflow.db. <b>Results:</b> reports/validation_metrics.json, "
            "reports/test_metrics.json, and reports/predictions.csv.",
            styles["BodySmall"],
        ),
        PageBreak(),
        Paragraph("Run the project on Windows", styles["Section"]),
        Paragraph(
            "Open PowerShell in the project directory. Install declared dependencies "
            "if setting up a fresh environment, then run the Prefect workflow:",
            styles["BodySmall"],
        ),
        Preformatted(
            "cd C:\\Users\\venku\\OneDrive\\Desktop\\4837-industrial-ai-compressor-mlops\n"
            ".\\venv\\Scripts\\Activate.ps1\n"
            "python -m pip install -r requirements.txt\n"
            "python workflow.py",
            styles["CodeBlock"],
        ),
        Paragraph(
            "The workflow regenerates both datasets and splits, fits/evaluates the models, "
            "logs MLflow runs, saves the selected fitted pipeline, and writes validation "
            "and locked-test metrics. To run individual stages:",
            styles["BodySmall"],
        ),
        Preformatted(
            "python generate_data.py\n"
            "python train.py\n"
            "python -m pytest -q",
            styles["CodeBlock"],
        ),
        Paragraph("Start and test the API", styles["Section"]),
        Preformatted(
            "python -m uvicorn app:app --host 127.0.0.1 --port 8000",
            styles["CodeBlock"],
        ),
        Paragraph("In a second PowerShell window:", styles["BodySmall"]),
        Preformatted(
            "Invoke-RestMethod http://127.0.0.1:8000/health\n"
            "$body = '{\"discharge_pressure\":8.5,\"motor_temperature\":82,\"vibration\":6.2,' +\n"
            "  '\"duty_cycle\":75,\"days_since_service\":90,\"filter_pressure_drop\":1.1,' +\n"
            "  '\"cooling_airflow\":72,\"standby_compressor\":0}'\n"
            "Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post `\n"
            "  -ContentType 'application/json' -Body $body",
            styles["CodeBlock"],
        ),
        Paragraph(
            "The health route returns status and model name. The predict route returns "
            "prediction 0/1 and a human-readable status. Invalid values are rejected "
            "with HTTP 422 (for example, negative vibration or duty cycle above 100%).",
            styles["BodySmall"],
        ),
        Paragraph("Batch predictions", styles["Section"]),
        Preformatted(
            "python predict.py --input data\\splits\\v1_test.csv "
            "--output reports\\predictions.csv",
            styles["CodeBlock"],
        ),
        Paragraph(
            "The CSV output contains record_id and prediction columns. Example output:",
            styles["BodySmall"],
        ),
    ]
    preview_rows = [["record_id", "prediction"]]
    preview_rows.extend([[row["record_id"], row["prediction"]] for row in prediction_preview])
    preview = Table(preview_rows, colWidths=[35 * mm, 35 * mm])
    preview.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183B56")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C6D1")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6F8")]),
    ]))
    story.extend([preview, PageBreak(), Paragraph("Experiments and measured results", styles["Section"])])
    story.append(Paragraph(
        "Models were compared using validation data only; the locked test set was not "
        "used for selection. Primary selection metric: macro F1. The engineered-feature "
        "logistic model was selected (validation macro F1 0.8057).",
        styles["BodySmall"],
    ))
    story.extend(metric_table(validation))
    story.append(Spacer(1, 8))
    for version in ("v1", "v2", "pooled"):
        story.append(Paragraph(f"Locked test: {version.upper()}", styles["Section"]))
        story.extend(metric_table({
            "final": test[version]["final"],
            "baseline": test[version]["baseline"],
        }))
    story.extend([
        Spacer(1, 8),
        Paragraph("Automation and verification", styles["Section"]),
        Paragraph(
            "Prefect orchestrates generation and training. GitHub Actions is configured "
            "to generate data, train, and run tests. The local verification completed "
            "with 4 tests passing. API checks confirmed healthy status, valid prediction "
            "responses, and invalid-input rejection. MLflow experiment data is stored "
            "in mlflow.db.",
            styles["BodySmall"],
        ),
        Paragraph("Download this document", styles["Section"]),
        Paragraph(
            "The generated PDF is saved as reports/set08_report.pdf in the project folder. "
            "Use the PDF file link shown in the chat to open or download it. In VS Code, "
            "you can also open the project folder, browse to reports, and select "
            "set08_report.pdf.",
            styles["BodySmall"],
        ),
    ])
    document.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(REPORTS / "set08_report.pdf")


if __name__ == "__main__":
    main()
