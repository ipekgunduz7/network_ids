# Multi-Class Network Intrusion Detection System (CIC-IDS2017)

This project is an end-to-end machine learning study on the **CIC-IDS2017** dataset. It processes large-scale network flow data, trains a multi-class classification model, and evaluates its performance using rigorous validation.

## 📂 Project Structure
- `clean_raw_cic_data.py`: Big Data cleaning pipeline using **Dask** with proper encoding handling and time-based feature generation.
- `real_data_pipeline.py`: Feature engineering, **random stratified split** (70/30), hyperparameter tuning with **GridSearchCV**, and model training with `class_weight='balanced'`.
- `test_pipeline.py`: **Automated validation** script to check the integrity of `metrics.json` and CSV schemas.
- `dashboard.py`: Interactive **Streamlit** dashboard for multi-class visualization.
- `generate_report.py`: Generates a **PDF report** with class-level performance metrics.

## 🛠️ Technologies Used
- Python, Pandas, NumPy
- Dask (Out-of-Core Processing)
- Scikit-learn (Random Forest, GridSearchCV)
- Joblib (Model Persistence)
- Plotly, Streamlit (Visualization)

## 📊 Dataset
The **CIC-IDS2017** dataset is a publicly available benchmark containing labeled network flows (BENIGN, DDoS, PortScan, etc.). Large files are excluded from GitHub; run `clean_raw_cic_data.py` to reproduce them.

## 🚀 How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Clean the raw data: `python clean_raw_cic_data.py`
3. Train and evaluate the multi-class model: `python real_data_pipeline.py`
4. Validate the pipeline: `python test_pipeline.py`
5. Generate the PDF report: `python generate_report.py`
6. Run the dashboard: `streamlit run dashboard.py`

## 🎯 Key Results
- **Multi-Class Classification:** Detects 15 attack types (DDoS, PortScan, Bot, Web Attacks, etc.).
- **Best Parameters:** `max_depth: None`, `n_estimators: 100` (found via `GridSearchCV`).
- **Overall Accuracy:** ~95.75%
- **ROC-AUC (OvR, Weighted):** ~0.9989
- **Automated Validation:** Ensures pipeline outputs are consistent and error-free.

## ⚠️ Scope
This is a **batch classification study** with a focus on rigorous model evaluation. It does not perform real-time packet capture, but demonstrates how to handle large, imbalanced, and multi-class security datasets.

> **Note:** The raw CIC-IDS2017 dataset (MachineLearningCVE folder) is **excluded from GitHub** due to its large size (1.27 GB). To reproduce the results, download the dataset from the official source and place it in a folder named `MachineLearningCVE` inside the project directory. Then run `clean_raw_cic_data.py` to generate the cleaned data.