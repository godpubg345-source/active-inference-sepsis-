import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from inference_engine import ActiveInferenceEngine

def discretize_observation(row):
    # HR: <70 (0:Low), 70-90 (1:Normal), >90 (2:High - Early Sepsis Sign)
    # Adjusted based on actual data: Sepsis patients have HR 76-103
    hr_val = 1 # Normal
    if row['HR'] < 70: hr_val = 0
    elif row['HR'] > 90: hr_val = 2  # More sensitive: >90 instead of >100
    
    # MAP: <75 (0:Low - Shock), 75-95 (1:Normal), >95 (2:High)
    # Adjusted: Sepsis MAP drops to 63-90 range
    map_val = 1 # Normal
    if row['MAP'] < 75: map_val = 0  # More sensitive: <75 instead of <65
    elif row['MAP'] > 95: map_val = 2
    
    # Lactate: <1.5 (0:Normal), >=1.5 (1:Elevated - Early Sign)
    # Adjusted: Sepsis lactate is 1.2-3.0
    lac_val = 0 # Normal
    if row['Lactate'] >= 1.5: lac_val = 1  # More sensitive: >=1.5 instead of >=2.0
    
    return [hr_val, map_val, lac_val]

def run_simulation(data_path, output_path):
    print(f"Loading data from: {data_path}")
    if not os.path.exists(data_path):
        print("Error: Data file not found!")
        return

    df = pd.read_csv(data_path)
    engine = ActiveInferenceEngine()
    
    results = []
    
    patient_ids = df['PatientID'].unique()
    print(f"Simulating {len(patient_ids)} patients...")
    
    for pid in patient_ids:
        p_data = df[df['PatientID'] == pid].sort_values('Hour')
        engine.reset() # crucial: reset belief for new patient
        
        for _, row in p_data.iterrows():
            # 1. Get discrete observations from vitals
            obs = discretize_observation(row)
            
            # 2. Run Inference
            belief = engine.update_belief(obs)
            
            # 3. Get diagnosis
            diagnosis, conf, _ = engine.get_diagnosis()
            
            results.append({
                'PatientID': pid,
                'Hour': row['Hour'],
                'TrueState': row['State_GroundTruth'], # 0:Healthy, 1:Sepsis
                'Pred_Healthy': round(belief[0], 4),
                'Pred_EarlySepsis': round(belief[1], 4),
                'Pred_Shock': round(belief[2], 4),
                'Diagnosis': diagnosis,
                'Confidence': round(conf, 4)
            })
            
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)
    print(f"Simulation complete. Results saved to: {output_path}")

if __name__ == "__main__":
    # Define paths relative to the script location or hardcoded for the user's setup
    # Assuming script is in src/, data is in ../data
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR) # Go up one level
    
    DATA_FILE = os.path.join(PROJECT_ROOT, "data", "synthetic_icu_data.csv")
    OUTPUT_FILE = os.path.join(PROJECT_ROOT, "notebooks", "simulation_results.csv")
    
    # Fallback to absolute path if running from weird context
    if not os.path.exists(DATA_FILE):
        DATA_FILE = r"C:\Users\Omen\OneDrive\Desktop\PHD\data\synthetic_icu_data.csv"
        OUTPUT_FILE = r"C:\Users\Omen\OneDrive\Desktop\PHD\notebooks\simulation_results.csv"

    run_simulation(DATA_FILE, OUTPUT_FILE)
