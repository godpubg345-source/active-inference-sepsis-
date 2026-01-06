import numpy as np
import pandas as pd
import os

class PatientGenerator:
    def __init__(self, num_patients=100, simulation_hours=48):
        self.num_patients = num_patients
        self.hours = simulation_hours
        
    def generate_dynamics(self, patient_id):
        """
        Simulates a patient's trajectory.
        50% chance of developing Sepsis around Hour 10-20.
        """
        is_septic = np.random.rand() > 0.5
        onset_hour = np.random.randint(10, 30) if is_septic else -1
        
        data = []
        
        # Base Vitals (Healthy)
        hr_base = 75 + np.random.normal(0, 5)
        map_base = 85 + np.random.normal(0, 5) # Mean Arterial Pressure
        temp_base = 37.0 + np.random.normal(0, 0.2)
        lactate_base = 1.0 + np.random.normal(0, 0.2)
        
        for t in range(self.hours):
            # Evolution
            current_state = 0 # Healthy
            
            hr = hr_base + np.random.normal(0, 2)
            bp_map = map_base + np.random.normal(0, 2)
            temp = temp_base + np.random.normal(0, 0.1)
            lactate = lactate_base + np.random.normal(0, 0.1)
            
            if is_septic and t >= onset_hour:
                current_state = 1 # Sepsis Active
                deterioration_factor = (t - onset_hour) * 0.5
                
                # Sepsis pattern: HR UP, BP DOWN, Temp UP/DOWN, Lactate UP
                hr += 10 + deterioration_factor * 1.5
                bp_map -= 5 + deterioration_factor * 1.2
                temp += 0.5 + np.random.normal(0, 0.3)
                lactate += 0.5 + deterioration_factor * 0.2
            
            data.append({
                'PatientID': patient_id,
                'Hour': t,
                'State_GroundTruth': current_state, # Hidden from agent usually
                'HR': round(hr, 1),
                'MAP': round(bp_map, 1),
                'Temp': round(temp, 1),
                'Lactate': round(lactate, 1)
            })
            
        return pd.DataFrame(data)

    def save_dataset(self, output_dir):
        all_data = []
        print(f"Generating {self.num_patients} synthetic patients...")
        
        for i in range(self.num_patients):
            df = self.generate_dynamics(i)
            all_data.append(df)
            
        full_df = pd.concat(all_data, ignore_index=True)
        
        save_path = os.path.join(output_dir, "synthetic_icu_data.csv")
        full_df.to_csv(save_path, index=False)
        print(f"Dataset saved to: {save_path}")
        return full_df

if __name__ == "__main__":
    # Save to the data folder in our workspace
    # Since we are running in the agent context, we use the local relative path usually,
    # but for the user's project we target the specific Desktop path.
    # Note: When running manually, user needs to ensure path exists.
    
    # Target Path (User's OneDrive Desktop Folder)
    TARGET_DIR = r"C:\Users\Omen\OneDrive\Desktop\PHD\data"
    
    # Fallback to current directory if target doesn't exist (for testing)
    if not os.path.exists(TARGET_DIR):
        os.makedirs("data", exist_ok=True)
        TARGET_DIR = "data"
        
    gen = PatientGenerator(num_patients=50, simulation_hours=24)
    gen.save_dataset(TARGET_DIR)
