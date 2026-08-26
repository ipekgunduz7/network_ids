import streamlit as st
import pandas as pd
import plotly.express as px
import json
import joblib

# Load data, metrics, and model
df = pd.read_csv("full_week_cic_results.csv", encoding='utf-8')
metrics = json.load(open("metrics.json"))
model = joblib.load("ids_model.pkl")

# Order days
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
df['Day'] = pd.Categorical(df['Day'], categories=day_order, ordered=True)

st.set_page_config(page_title="Network IDS", layout="wide")
st.title("Network Intrusion Detection System (CIC-IDS2017)")
st.markdown("### Multi-Class Classification & Visualization Study")

# Metrics based on test set
col1, col2, col3, col4 = st.columns(4)
col1.metric("Test Accuracy", f"{metrics['accuracy']*100:.2f}%")
if metrics.get('roc_auc') is not None:
    col2.metric("ROC-AUC (OvR)", f"{metrics['roc_auc']:.4f}")
else:
    col2.metric("ROC-AUC (OvR)", "N/A")
col3.metric("Detected Attacks (Test)", int(df['predicted_anomaly'].sum()))
col4.metric("Unique Attack Types", df['Label'].nunique())

# Tabs
tab1, tab2, tab3 = st.tabs(["Overview", "Model Performance", "Attack Details"])

# --- TAB 1: OVERVIEW ---
with tab1:
    st.subheader("Attack Count by Day")
    daily_counts = df[df['Label'] != 'BENIGN'].groupby('Day', observed=True).size().reset_index(name='Count')
    fig_day = px.bar(daily_counts, x='Day', y='Count', title="Total Attacks per Day")
    st.plotly_chart(fig_day, use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Ground Truth: Attack Type Distribution")
        attack_counts = df['Label'].value_counts().reset_index()
        attack_counts.columns = ['Attack Type', 'Count']
        fig1 = px.pie(attack_counts, names='Attack Type', values='Count')
        st.plotly_chart(fig1, use_container_width=True)

    with col_right:
        st.subheader("Ground Truth: Top 10 Attacks")
        attacks_only = df[df['Label'] != 'BENIGN']
        top_attacks = attacks_only['Label'].value_counts().head(10).reset_index()
        top_attacks.columns = ['Attack Type', 'Count']
        fig2 = px.bar(top_attacks, x='Count', y='Attack Type', orientation='h')
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Network Flow Analysis")
    fig3 = px.scatter(df.sample(min(2000, len(df))), x='Flow Duration', y='Total Fwd Packets', color='Label',
                      hover_data=['Day'])
    st.plotly_chart(fig3, use_container_width=True)

# --- TAB 2: MODEL PERFORMANCE ---
with tab2:
    st.subheader("Multi-Class Model Evaluation on Unseen Test Data")
    st.write(f"**Accuracy:** {metrics['accuracy']*100:.2f}%")
    if metrics.get('roc_auc') is not None:
        st.write(f"**ROC-AUC (OvR, Weighted):** {metrics['roc_auc']:.4f}")
    else:
        st.info("ROC-AUC could not be calculated due to missing classes in the test set.")
    if 'best_params' in metrics:
        st.write(f"**Best Hyperparameters:** Max Depth: {metrics['best_params']['max_depth'] if metrics['best_params']['max_depth'] is not None else 'Unlimited'}, Estimators: {metrics['best_params']['n_estimators']}")

    # Classification Report (All classes)
    st.subheader("Classification Report")
    cr = metrics['classification_report']
    cr_df = pd.DataFrame(cr).transpose()
    st.dataframe(cr_df)

    # Confusion Matrix (All classes)
    st.subheader("Confusion Matrix")
    cm = metrics['confusion_matrix']
    class_labels = metrics.get('classes', ['Normal'] + [str(i) for i in range(len(cm)-1)])
    fig_cm = px.imshow(cm, text_auto=True, labels=dict(x="Predicted", y="True"),
                       x=class_labels, y=class_labels)
    st.plotly_chart(fig_cm, use_container_width=True)

    # Feature Importance
    st.subheader("Feature Importance")
    sample_df = df.sample(5000, random_state=42)
    X_sample = sample_df[model.feature_names_in_]
    
    importances = model.feature_importances_
    feature_imp = pd.Series(importances, index=X_sample.columns).sort_values(ascending=False).head(10)
    fig4 = px.bar(feature_imp, x=feature_imp.values, y=feature_imp.index, orientation='h', title="Top 10 Features")
    st.plotly_chart(fig4, use_container_width=True)

# --- TAB 3: ATTACK DETAILS ---
with tab3:
    st.subheader("Detailed List of Detected Attacks")
    # Binary filter: only show actual attacks (not BENIGN)
    attacks_df = df[df['predicted_anomaly'] == 1]
    if not attacks_df.empty:
        columns_to_show = ['Day', 'Timestamp', 'Destination Port', 'predicted_label']  
        if 'Source IP' in attacks_df.columns:
            columns_to_show = ['Day', 'Timestamp', 'Source IP', 'Destination Port', 'predicted_label']
        st.dataframe(attacks_df[columns_to_show].head(50))
    else:
        st.info("No attacks detected in this view.")