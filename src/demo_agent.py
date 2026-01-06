import numpy as np
import time

class MedicalActiveInferenceAgent:
    def __init__(self):
        # States: [0: Healthy, 1: Sepsis]
        self.num_states = 2
        # Belief state (probability of being in each state) - starts agnostic
        self.belief = np.array([0.5, 0.5]) 
        
        # Observations: [0: Normal Vitals, 1: Abnormal Vitals]
        # Actions: [0: Observe Only, 1: Give Antibiotics, 2: Order Lactate Test]
        
        # Generative Model (Likelihood): P(Observation | State)
        # If Healthy (0): 90% Normal, 10% Abnormal
        # If Sepsis (1): 20% Normal, 80% Abnormal
        self.A = np.array([[0.9, 0.2],  # P(Obs=Normal | State)
                           [0.1, 0.8]]) # P(Obs=Abnormal | State)
        
        # Transition Model (Dynamics): P(Next State | Current State, Action)
        # Default: State doesn't change much
        self.B = np.eye(self.num_states)
        
    def infer_state(self, observation_idx):
        """
        Updates belief based on new observation (Minimizing Variational Free Energy)
        posterior ~ likelihood * prior
        """
        # Get likelihood of this observation for both states
        likelihood = self.A[observation_idx, :]
        
        # Bayes Update
        posterior_unnormalized = likelihood * self.belief
        self.belief = posterior_unnormalized / np.sum(posterior_unnormalized)
        return self.belief

    def calculate_expected_free_energy(self):
        """
        Calculates G (Expected Free Energy) for potential actions.
        Simple heuristic for demo: High Uncertainty -> Seek Information (Test). High Certainty of Sepsis -> Treat.
        """
        uncertainty = -np.sum(self.belief * np.log(self.belief + 1e-6))
        
        scores = {}
        
        # Action 0: Observe Only
        scores['Observe'] = -uncertainty # Dislike uncertainty
        
        # Action 1: Antibiotics
        # High reward if Sepsis (State 1) is high. Big penalty if Healthy (State 0).
        risk_score = (self.belief[1] * 10.0) - (self.belief[0] * 50.0)
        scores['Treat'] = risk_score
        
        # Action 2: Order Lab Test (Reduces uncertainty in future - illustrative)
        # In a real POMDP this is calculated via entropy reduction
        info_gain = 2.0 if uncertainty > 0.4 else 0.0 # Only useful if unsure
        scores['Order Lab'] = info_gain
        
        return scores

    def step(self, real_patient_state):
        # 1. Generate Observation from Reality
        obs_prob = self.A[:, real_patient_state]
        observation = np.random.choice([0, 1], p=obs_prob)
        obs_name = "Normal Vitals" if observation == 0 else "High Fever/Low BP"
        
        print(f"\n--- New Observation: {obs_name} ---")
        
        # 2. Perception (Inference)
        old_belief = self.belief.copy()
        self.infer_state(observation)
        print(f"Belief Updated: Healthy={old_belief[0]:.2f} -> {self.belief[0]:.2f}, Sepsis={old_belief[1]:.2f} -> {self.belief[1]:.2f}")
        
        # 3. Action Selection
        scores = self.calculate_expected_free_energy()
        best_action = max(scores, key=scores.get)
        
        print(f"Internal Calculation (G): {scores}")
        print(f"AGENCY DECISION: **{best_action}**")
        
        return best_action

if __name__ == "__main__":
    agent = MedicalActiveInferenceAgent()
    
    # Simulate a Patient developing Sepsis
    print("Initializing Active Inference Agent for ICU...")
    print("Patient enters. Hidden State: SEPSIS (Unknown to Agent)")
    real_state = 1 # Sepsis
    
    for t in range(5):
        print(f"\n[Time Step {t+1}]")
        action = agent.step(real_state)
        
        if action == "Treat":
            print("\n>>> CRITICAL ACTION: Antibiotics Administered. Patient Saved.")
            break
        elif action == "Order Lab":
            print(">>> Agent requests more data to reduce uncertainty...")
        
        time.sleep(1)
