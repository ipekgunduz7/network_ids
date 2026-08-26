# generate_report.py
# Generates a PDF report using real metrics from metrics.json

import json
from fpdf import FPDF
import datetime

# Load metrics
with open("metrics.json", "r") as f:
    metrics = json.load(f)

# Extract values
accuracy = metrics["accuracy"] * 100
roc_auc = metrics["roc_auc"]
conf_matrix = metrics["confusion_matrix"]
cr = metrics["classification_report"]

# Class-level metrics filtering
# Exclude "accuracy", "macro avg", and "weighted avg" keys
class_metrics = []
for class_name, class_data in cr.items():
    if class_name in ("accuracy", "macro avg", "weighted avg"):
        continue
    if isinstance(class_data, dict):
        precision = class_data.get("precision", 0) * 100
        recall = class_data.get("recall", 0) * 100
        f1 = class_data.get("f1-score", 0) * 100
        support = int(class_data.get("support", 0))  # Convert to int
        class_metrics.append((class_name, precision, recall, f1, support))

# Sort by F1-score (ascending - worst first)
class_metrics.sort(key=lambda x: x[3])

# Initialize PDF
pdf = FPDF()
pdf.add_page()

# Title
pdf.set_font("Arial", style="B", size=18)
pdf.cell(200, 10, txt="CIC-IDS2017 Multi-Class Attack Classification Study", ln=1, align="C")
pdf.set_font("Arial", size=12)
pdf.cell(200, 10, txt="Date: " + datetime.date.today().strftime("%B %d, %Y"), ln=1, align="C")
pdf.ln(10)

# 1. Introduction
pdf.set_font("Arial", style="B", size=14)
pdf.cell(200, 10, txt="1. Introduction", ln=1)
pdf.set_font("Arial", size=12)
pdf.multi_cell(0, 10, txt="This project is an end-to-end data analytics and machine learning study on the CIC-IDS2017 dataset. It processes large-scale network flow data, trains a multi-class classification model, and evaluates its performance on unseen test data.")

# 2. Methodology
pdf.ln(5)
pdf.set_font("Arial", style="B", size=14)
pdf.cell(200, 10, txt="2. Methodology", ln=1)
pdf.set_font("Arial", size=12)
pdf.multi_cell(0, 10, txt="- Data Acquisition: Raw CIC-IDS2017 dataset (1.27 GB) from the official UNB source.\n- Big Data Processing: Used Dask for Out-of-Core processing.\n- Model: Random Forest classifier with class_weight='balanced' and hyperparameter tuning (GridSearchCV).\n- Split: Random stratified split (70% train, 30% test).\n- Evaluation: Accuracy, ROC-AUC, Classification Report, and Confusion Matrix computed on the unseen test set.")

# 3. Results
pdf.ln(5)
pdf.set_font("Arial", style="B", size=14)
pdf.cell(200, 10, txt="3. Results", ln=1)
pdf.set_font("Arial", size=12)
pdf.multi_cell(0, 10, txt=f"- Overall Accuracy: {accuracy:.2f}%\n- ROC-AUC (OvR, Weighted): {roc_auc:.4f}\n- Confusion Matrix: {conf_matrix}")

pdf.ln(5)
pdf.set_font("Arial", style="B", size=12)
pdf.cell(200, 10, txt="Class-Level Performance (Worst F1 first):", ln=1)
pdf.ln(3)

# Table for all classes (sorted by F1 ascending)
pdf.set_font("Arial", size=10)
header = ["Class", "Precision", "Recall", "F1-Score", "Support"]
col_widths = [45, 25, 25, 25, 20]

# Draw header
pdf.set_font("Arial", style="B", size=10)
for i, h in enumerate(header):
    pdf.cell(col_widths[i], 10, h, border=1, align="C")
pdf.ln()

# Draw rows
pdf.set_font("Arial", size=10)
for name, prec, rec, f1, sup in class_metrics:
    # Truncate class name if too long
    display_name = name[:40]
    pdf.cell(col_widths[0], 10, display_name, border=1, align="L")
    pdf.cell(col_widths[1], 10, f"{prec:.2f}%", border=1, align="C")
    pdf.cell(col_widths[2], 10, f"{rec:.2f}%", border=1, align="C")
    pdf.cell(col_widths[3], 10, f"{f1:.2f}%", border=1, align="C")
    pdf.cell(col_widths[4], 10, str(sup), border=1, align="C")
    pdf.ln()

# 4. Conclusion
pdf.ln(10)
pdf.set_font("Arial", style="B", size=14)
pdf.cell(200, 10, txt="4. Conclusion", ln=1)
pdf.set_font("Arial", size=12)
pdf.multi_cell(0, 10, txt="The project demonstrates how to handle and analyze large, labeled network datasets. The high ROC-AUC score indicates strong overall discrimination. However, the class-level metrics reveal the importance of evaluating per-class performance. Some minority classes, such as Bot and Infiltration, show very low F1-scores despite high overall accuracy, highlighting the challenges of class imbalance in network security datasets.")

# Save PDF
pdf.output("IDS_Report.pdf")
print("✅ PDF report generated successfully with real metrics!")