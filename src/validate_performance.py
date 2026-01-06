import pandas as pd
import numpy as np
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def get_baseline_prediction(row):
    # Simple Rule-based Baseline (like qSOFA)
    # If Hypotensive (MAP < 65) OR High Lactate (> 2.0) -> Flag Sepsis
    if row['MAP'] < 65 or row['Lactate'] >= 2.0:
        return 1
    return 0

def calculate_metrics(y_true, y_pred, name="Model"):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return {
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4)
    }

def calculate_detection_time(df, pred_col, target_state=1):
    # Calculate how many hours EARLIER the model detected sepsis compared to Ground Truth onset
    # Note: Ground Truth onset is when TrueState becomes 1.
    
    delays = []
    
    septic_patients = df[df['TrueState'] == 1]['PatientID'].unique()
    
    for pid in septic_patients:
        p_data = df[df['PatientID'] == pid].sort_values('Hour')
        
        # Find True Onset
        true_onset = p_data[p_data['TrueState'] == 1]['Hour'].min()
        
        if pd.isna(true_onset): continue
        
        # Find Model Detection (First time pred == 1)
        # We look a bit before true onset too (early detection)
        detected_rows = p_data[p_data[pred_col] == 1]
        
        if detected_rows.empty:
            model_onset = np.nan # Missed it
        else:
            model_onset = detected_rows['Hour'].min()
            
        if not pd.isna(model_onset):
            # Negative values mean EARLY detection (Good)
            # Positive values mean LATE detection (Bad)
            delay = model_onset - true_onset
            delays.append(delay)
            
    return np.mean(delays) if delays else 0

def run_validation(truth_path, agent_results_path, output_path):
    print("Loading datasets...")
    if not os.path.exists(truth_path) or not os.path.exists(agent_results_path):
        print("Error: Files not found.")
        return

    # Load Ground Truth (Vitals)
    df_truth = pd.read_csv(truth_path)
    
    # Load Agent Results (Beliefs)
    df_agent = pd.read_csv(agent_results_path)
    
    # Rename Ground Truth column to match Agent results
    df_truth = df_truth.rename(columns={'State_GroundTruth': 'TrueState'})
    
    # Merge them
    merged = pd.merge(df_truth, df_agent, on=['PatientID', 'Hour', 'TrueState'])
    
    # 1. Generate Baseline Predictions
    merged['Baseline_Pred'] = merged.apply(get_baseline_prediction, axis=1)
    
    # 2. Generate Agent Binary Predictions
    # If Sepsis + Shock belief > 0.25 -> Predict Sepsis (more sensitive)
    merged['Agent_Pred'] = ((merged['Pred_EarlySepsis'] + merged['Pred_Shock']) > 0.25).astype(int)
    
    # 3. Calculate Classification Metrics
    metrics_agent = calculate_metrics(merged['TrueState'], merged['Agent_Pred'], "Active Inference Agent")
    metrics_baseline = calculate_metrics(merged['TrueState'], merged['Baseline_Pred'], "Standard Rule-Based")
    
    results = pd.DataFrame([metrics_agent, metrics_baseline])
    
    print(f"DEBUG: Agent Positive Predictions: {merged['Agent_Pred'].sum()} out of {len(merged)}")
    print(f"DEBUG: Baseline Positive Predictions: {merged['Baseline_Pred'].sum()} out of {len(merged)}")
    
    # 4. Calculate Detection Delay (Crucial for PhD)
    # We only care about detection on patients who ACTUALLY got sepsis
    avg_delay_agent = calculate_detection_time(merged, 'Agent_Pred')
    avg_delay_baseline = calculate_detection_time(merged, 'Baseline_Pred')
    
    print("\n--- PERFORMANCE REPORT ---")
    print(results.to_string(index=False))
    print("\n--- EARLY WARNING CAPABILITY ---")
    
    # Check if we actually detected anything
    if merged['Agent_Pred'].sum() == 0:
        print("WARNING: Agent did not flag ANY Sepsis cases. Check Thresholds.")
        avg_delay_agent = 999
    
    print(f"Agent Average Detection Time: {avg_delay_agent:.1f} hours (relative to onset)")
    print(f"Baseline Average Detection Time: {avg_delay_baseline:.1f} hours (relative to onset)")
    
    if avg_delay_agent < avg_delay_baseline and avg_delay_agent != 999:
        diff = avg_delay_baseline - avg_delay_agent
        print(f"\nCONCLUSION: Active Inference Agent detects Sepsis {diff:.1f} hours earlier than standard rules.")
    
    # Save Report
    with open(output_path, 'w') as f:
        f.write("# Validation Report\n\n")
        f.write("## Classification Metrics\n")
        f.write(results.to_string(index=False))
        f.write("\n\n## Early Detection Analysis\n")
        f.write(f"* **Active Inference Delay:** {avg_delay_agent:.1f} hours\n")
        f.write(f"* **Baseline Delay:** {avg_delay_baseline:.1f} hours\n")

if __name__ == "__main__":
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
    
    TRUTH_FILE = os.path.join(PROJECT_ROOT, "data", "synthetic_icu_data.csv")
    AGENT_FILE = os.path.join(PROJECT_ROOT, "notebooks", "simulation_results.csv")
    REPORT_FILE = os.path.join(PROJECT_ROOT, "notebooks", "validation_report.md")
    
    # Fallback
    if not os.path.exists(TRUTH_FILE):
        TRUTH_FILE = r"C:\Users\Omen\OneDrive\Desktop\PHD\data\synthetic_icu_data.csv"
        AGENT_FILE = r"C:\Users\Omen\OneDrive\Desktop\PHD\notebooks\simulation_results.csv"
        REPORT_FILE = r"C:\Users\Omen\OneDrive\Desktop\PHD\notebooks\validation_report.md"
        
    run_validation(TRUTH_FILE, AGENT_FILE, REPORT_FILE)
