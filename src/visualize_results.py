import pandas as pd
import matplotlib.pyplot as plt
import os
import random

def plot_patient_trajectory(df, patient_id, output_dir):
    p_data = df[df['PatientID'] == patient_id].sort_values('Hour')
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot Beliefs
    ax.plot(p_data['Hour'], p_data['Pred_Healthy'], label='Belief: Healthy', color='green', linestyle='--')
    ax.plot(p_data['Hour'], p_data['Pred_EarlySepsis'], label='Belief: Early Sepsis', color='orange', linewidth=2)
    ax.plot(p_data['Hour'], p_data['Pred_Shock'], label='Belief: Septic Shock', color='red', linewidth=2)
    
    # Plot Ground Truth (Shaded Region)
    sepsis_active = p_data[p_data['TrueState'] == 1]
    if not sepsis_active.empty:
        ax.axvspan(sepsis_active['Hour'].min(), sepsis_active['Hour'].max(), color='red', alpha=0.1, label='True Sepsis State')
    
    ax.set_title(f"Patient {patient_id}: Active Inference Agent Belief Tracking")
    ax.set_xlabel("Hour in ICU")
    ax.set_ylabel("Agent Confidence (Probability)")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    save_path = os.path.join(output_dir, f"patient_{patient_id}_trajectory.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved plot: {save_path}")

def run_visualization(results_path, output_dir):
    if not os.path.exists(results_path):
        print("Results file not found.")
        return
        
    df = pd.read_csv(results_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # Select 3 Random Septic Patients and 3 Random Healthy
    septic_pids = df[df['TrueState'] == 1]['PatientID'].unique()
    healthy_pids = df[df['TrueState'] == 0]['PatientID'].unique()
    
    selected_pids = []
    if len(septic_pids) > 0: selected_pids.extend(random.sample(list(septic_pids), min(3, len(septic_pids))))
    if len(healthy_pids) > 0: selected_pids.extend(random.sample(list(healthy_pids), min(3, len(healthy_pids))))
    
    print(f"Plotting results for patients: {selected_pids}")
    
    for pid in selected_pids:
        plot_patient_trajectory(df, pid, output_dir)

if __name__ == "__main__":
    # Define paths relative to the script location or hardcoded
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
    
    RESULTS_FILE = os.path.join(PROJECT_ROOT, "notebooks", "simulation_results.csv")
    PLOTS_DIR = os.path.join(PROJECT_ROOT, "notebooks", "plots")
    
    # Fallback
    if not os.path.exists(RESULTS_FILE):
        RESULTS_FILE = r"C:\Users\Omen\OneDrive\Desktop\PHD\notebooks\simulation_results.csv"
        PLOTS_DIR = r"C:\Users\Omen\OneDrive\Desktop\PHD\notebooks\plots"
        
    run_visualization(RESULTS_FILE, PLOTS_DIR)
