# test_pipeline.py
# Automated validation of the pipeline outputs

import json
import os
import pandas as pd

def check_metrics_schema():
    if not os.path.exists("metrics.json"):
        print("❌ ERROR: metrics.json not found!")
        return False
    with open("metrics.json", "r") as f:
        metrics = json.load(f)
    
    required_keys = ["accuracy", "confusion_matrix", "classification_report"]
    missing_keys = [k for k in required_keys if k not in metrics]
    
    if missing_keys:
        print(f"❌ ERROR: Missing keys in metrics.json: {missing_keys}")
        return False
    
    print("✅ metrics.json schema is correct.")
    return True

def check_csv_schema():
    if not os.path.exists("full_week_cic_results.csv"):
        print("❌ ERROR: full_week_cic_results.csv not found!")
        return False
    
    df = pd.read_csv("full_week_cic_results.csv")
    required_columns = ["predicted_anomaly", "true_label", "predicted_label"]
    missing_columns = [c for c in required_columns if c not in df.columns]
    
    if missing_columns:
        print(f"❌ ERROR: Missing columns in CSV: {missing_columns}")
        return False
    
    print("✅ CSV schema is correct.")
    return True

def check_model_features():
    if not os.path.exists("ids_model.pkl"):
        print("❌ ERROR: ids_model.pkl not found!")
        return False
    
    import joblib
    model = joblib.load("ids_model.pkl")
    if not hasattr(model, "feature_names_in_"):
        print("❌ ERROR: Model does not have feature_names_in_ attribute!")
        return False
    
    print("✅ Model is ready.")
    return True

if __name__ == "__main__":
    print("=== PIPELINE VALIDATION TEST ===\n")
    
    checks = [check_metrics_schema(), check_csv_schema(), check_model_features()]
    
    if all(checks):
        print("\n🎉 ALL CHECKS PASSED! Pipeline is robust.")
    else:
        print("\n⚠️ ERROR: Some checks failed. Please fix the issues above.")