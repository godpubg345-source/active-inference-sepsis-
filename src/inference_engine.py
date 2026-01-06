import numpy as np
import sys
import os

# Ensure we can import locally
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from world_model import CriticalCareWorldModel

class ActiveInferenceEngine:
    def __init__(self):
        self.wm = CriticalCareWorldModel()
        self.A = self.wm.get_likelihood()
        
        # Initial Belief: [Healthy: 0.5, Early Sepsis: 0.3, Shock: 0.2]
        # More balanced prior to avoid strong bias towards Healthy
        self.prior = np.array([0.5, 0.3, 0.2])
        self.belief = self.prior.copy()
        
    def reset(self):
        self.belief = self.prior.copy()
        
    def update_belief(self, observations):
        """
        observations: list of indices [HR_idx, BP_idx, Lactate_idx]
        e.g., [2, 0, 1] -> High HR, Low BP, Elevated Lactate
        """
        # EXPONENTIAL FORGETTING: Mix prior with current belief
        # This prevents belief from accumulating too strongly over time
        forgetting_factor = 0.3  # 30% of prior mixed in each step
        prediction = (1 - forgetting_factor) * self.belief + forgetting_factor * self.prior
        
        # Compute Likelihood of the current observation vector
        # Likelihood = P(o1|s) * P(o2|s) * ...
        likelihood = np.ones(self.wm.num_states)
        
        for modality_idx, obs_value in enumerate(observations):
            modality_likelihood = self.A[modality_idx][obs_value, :]
            likelihood *= modality_likelihood
            
        # Bayes Update
        posterior_unnormalized = likelihood * prediction
        
        # Normalize
        if np.sum(posterior_unnormalized) == 0:
            self.belief = prediction 
        else:
            self.belief = posterior_unnormalized / np.sum(posterior_unnormalized)
        
        # Small epsilon floor to prevent zeros
        epsilon = 0.02
        self.belief = np.clip(self.belief, epsilon, 1.0 - epsilon)
        self.belief = self.belief / np.sum(self.belief)
            
        return self.belief

    def get_diagnosis(self):
        # Returns the state with highest probability
        best_state_idx = np.argmax(self.belief)
        confidence = self.belief[best_state_idx]
        return self.wm.state_names[best_state_idx], confidence, self.belief

if __name__ == "__main__":
    engine = ActiveInferenceEngine()
    
    # Test Case: Patient goes into Shock
    # High HR (2), Low BP (0), Elevated Lactate (1)
    obs = [2, 0, 1] 
    
    print("\n--- Test Observation: High HR, Low BP, High Lactate ---")
    belief = engine.update_belief(obs)
    
    diagnosis, conf, full_belief = engine.get_diagnosis()
    
    print(f"Diagnosis: {diagnosis}")
    print(f"Confidence: {conf*100:.1f}%")
    print(f"Full Belief State: {full_belief}")
    
    assert diagnosis == "Septic Shock", "Engine failed to detect shock!"
    print("Test Passed: Shock correctly identified.")
