import pandas as pd
import numpy as np
import joblib
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Load data
df = pd.read_csv("full_week_cleaned_data.csv", encoding='utf-8').sample(frac=0.1, random_state=42)
# Prepare features and multi-class labels
y = df['Label']
X = df.drop(columns=['Label', 'Timestamp', 'Day', 'Source IP', 'Destination IP', 'predicted_anomaly'], errors='ignore')
X = X.select_dtypes(include=['float64', 'int64'])

# Use stratified random split to ensure all classes appear in both train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

# Hyperparameter tuning
param_grid = {'n_estimators': [100, 200], 'max_depth': [10, 20, None]}
base_model = RandomForestClassifier(class_weight='balanced', random_state=42)
stratified_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
grid_search = GridSearchCV(base_model, param_grid, cv=stratified_cv, scoring='f1_weighted', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
print(f"Best Parameters: {grid_search.best_params_}")

# Evaluate on test set
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)

# ROC-AUC (if classes match)
try:
    roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
except ValueError:
    roc_auc = None
    print("Warning: ROC-AUC could not be calculated due to missing classes in the test set.")

print("=== MULTI-CLASS PERFORMANCE ON TEST DATA ===")
print(f"Accuracy: {best_model.score(X_test, y_test)*100:.2f}%")
if roc_auc is not None:
    print(f"ROC-AUC (OvR, Weighted): {roc_auc:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model
joblib.dump(best_model, "ids_model.pkl")

# Save metrics
metrics = {
    "accuracy": float(best_model.score(X_test, y_test)),
    "roc_auc": (float(roc_auc) if roc_auc is not None else 0.0),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    "classification_report": classification_report(y_test, y_pred, output_dict=True),
    "best_params": grid_search.best_params_,
    "classes": list(best_model.classes_)
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# Create the results CSV for the dashboard
test_df = df.loc[X_test.index].copy()
# Multi-class prediction (string labels)
test_df['predicted_label'] = best_model.predict(X_test)
# Binary anomaly flag (1 if attack, 0 if BENIGN) for compatibility
test_df['predicted_anomaly'] = test_df['predicted_label'].apply(lambda x: 1 if x != 'BENIGN' else 0)
test_df['true_label'] = y_test
test_df.to_csv("full_week_cic_results.csv", index=False)

print("✅ Model saved as 'ids_model.pkl'. Metrics saved as 'metrics.json'.")
print("✅ Results saved as 'full_week_cic_results.csv'.")