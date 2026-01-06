import numpy as np

def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)

class CriticalCareWorldModel:
    def __init__(self):
        """
        Defines the 'Mental Model' of the Doctor using POMDP matrices.
        
        Hidden States (S):
        0: Healthy
        1: Early Sepsis (Subtle signs)
        2: Septic Shock (Obvious signs)
        
        Observations (O):
        Modality 1: Heart Rate (Low, Normal, High)
        Modality 2: Blood Pressure (Low, Normal, High)
        Modality 3: Lactate (Normal, Elevated)
        """
        
        self.num_states = 3
        self.state_names = ["Healthy", "Early Sepsis", "Septic Shock"]
        
        # Dimensions for observations
        # [HR, BP, Lactate]
        self.num_obs = [3, 3, 2] 
        
        # --- A Matrix (Likelihood): P(Observation | State) ---
        # A[modality][observation, state]
        self.A = self._build_likelihood_matrix()
        
        # --- B Matrix (Transitions): P(Next State | Current State, Action) ---
        # For now, let's assume passive dynamics (Disease progression)
        # B[next_state, current_state, action]
        self.B = self._build_transition_matrix()
        
    def _build_likelihood_matrix(self):
        A = [np.zeros((no, self.num_states)) for no in self.num_obs]
        
        # --- Modality 0: Heart Rate (Low=0, Normal=1, High=2) ---
        # Healthy: Mostly Normal
        A[0][:, 0] = [0.05, 0.90, 0.05]
        # Early Sepsis: Tends Higher
        A[0][:, 1] = [0.05, 0.35, 0.60] 
        # Septic Shock: Very High
        A[0][:, 2] = [0.01, 0.09, 0.90]
        
        # --- Modality 1: Blood Pressure (Low=0, Normal=1, High=2) ---
        # Healthy: Normal
        A[1][:, 0] = [0.05, 0.90, 0.05]
        # Early Sepsis: Slight drop (Low/Normal)
        A[1][:, 1] = [0.40, 0.55, 0.05]
        # Shock: CRITICAL LOW
        A[1][:, 2] = [0.95, 0.05, 0.00]
        
        # --- Modality 2: Lactate (Normal=0, Elevated=1) ---
        # Healthy
        A[2][:, 0] = [0.95, 0.05]
        # Early Sepsis
        A[2][:, 1] = [0.40, 0.60]
        # Shock
        A[2][:, 2] = [0.05, 0.95]
        
        return A

    def _build_transition_matrix(self):
        # Default Dynamics (No Action / Wait)
        # Disease naturally progresses if untreated
        B = np.zeros((self.num_states, self.num_states, 1))
        
        # Healthy -> Healthy (Stable)
        B[:, 0, 0] = [0.95, 0.05, 0.00] 
        
        # Early Sepsis -> Shock (Deterioration)
        B[:, 1, 0] = [0.05, 0.80, 0.15]
        
        # Shock -> Shock (Stuck)
        B[:, 2, 0] = [0.00, 0.00, 1.00]
        
        return B
        
    def get_likelihood(self):
        return self.A

    def get_dynamics(self):
        return self.B
        
if __name__ == "__main__":
    wm = CriticalCareWorldModel()
    print("World Model Initialized.")
    print(f"Likelihood Matrix Shape (Modality 0): {wm.A[0].shape}")
    print("Example: Probability of High HR in Shock state:", wm.A[0][2, 2])
