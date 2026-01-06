# PhD Research Synopsis: Neuro-Symbolic Active Inference for Autonomous Medical "Reasoning"

## 1. Research Topic
**Title:** *Beyond Prediction: A Neuro-Symbolic Active Inference World Model for Causal Reasoning in Critical Care Diagnostics*

---

## 2. Problem Statement
**The "Stochastic Parrot" Crisis:**
Current State-of-the-Art (SOTA) Medical AI relies heavily on Transformer-based Large Language Models (LLMs) and Deep Convolutional Networks (CNNs). While these models excel at *pattern recognition* (e.g., detecting a tumor in an X-ray) and *text generation* (e.g., summarizing patient notes), they fundamentally lack **causal understanding** and **epistemic certainty**.
*   **Failure Mode:** An LLM can hallucinate a diagnosis because the probability of the next token is high, not because it logically deduced the pathology.
*   **Safety Critical Gap:** In an ICU setting, a model cannot just predict "Sepsis"; it must explain *why* it believes so and *actively check* (e.g., suggest a specific blood test) to confirm its hypothesis before recommending treatment. Current models are passive observers, not active agents.

---

## 3. Research Gap & Novelty
**What is missing in 2025/2026?**
Most research focuses on making Transformers *bigger* (GPT-5, Llama-4). Very few are working on making them *smarter* in a biological sense.
*   **Gap:** Lack of an "Internal World Model" that allows the AI to simulate the consequences of its diagnosis *before* stating it.
*   **Novelty:** This research proposes replacing the standard "Loss Function minimization" (Backpropagation) with **"Free Energy Minimization" (Active Inference)**. We propose a hybrid architecture where a Neural Network (Perception) feeds into a Symbolic World Model (Logic/Physics), creating an agent that "thinks" before it speaks.

---

## 4. Hypothesis
*We hypothesize that a Neuro-Symbolic Active Inference agent, equipped with a structured Medical Knowledge Graph as its 'World Model', will significantly outperform pure Transformer baselines in diagnostic accuracy and safety in low-data, high-uncertainty ICU environments, by actively minimizing epistemic uncertantity rather than just maximizing reward.*

---

## 5. Methodology (The "God-Tier" Architecture)

### Phase 1: The "Generative World Model" (The Brain)
Instead of a simple Feed-Forward Network, we build a **Hierarchical Partially Observable Markov Decision Process (POMDP)**.
*   **Inputs:** Vitals (ECG), Labs (CSV), Clinical Notes (Text).
*   **Latent States (Hidden Brain):** The model constructs a "Belief State" (e.g., *Patient has 60% chance of Sepsis*).
*   **Physics Engine:** A Symbolic module (Knowledge Graph) that enforces medical rules (e.g., *If Heart Rate > 120 AND Blood Pressure drops -> Shock is likely*). This prevents hallucinations.

### Phase 2: Active Inference (The Action Loop)
Unlike ChatGPT which answers immediately, this agent enters a **"Thinking Loop"**:
1.  **Prediction:** Model guesses "Sepsis".
2.  **Epistemic Check:** Model asks, "Am I sure? No, I am missing Lactate levels."
3.  **Action:** Instead of outputting a diagnosis, the Model outputs an *action*: "Order Lactate Test" or "Query Nurse for Temperature".
4.  **Update:** New data arrives -> Belief State updates -> Confidence increases.
5.  **Final Output:** Diagnosis delivered only when Free Energy (Uncertainty) is minimized below a safety threshold.

### Phase 3: Recursive Self-Correction
*   If the model's prediction turns out wrong (Patient didn't have Sepsis), the agent updates its internal World Model parameters (Synaptic Plasticity), effectively "learning from mistake" continuously, not just during training.

---

## 6. Expected Contributions
1.  **Architecture:** The first open-source **Neuro-Symbolic Active Inference** framework specifically tuned for multimodal medical data.
2.  **Metric:** A new evaluation metric **"Epistemic Safety Score (ESS)"** quantifying how well an AI knows *what it doesn't know*.
3.  **Application:** A functioning prototype (on Pi5/Edge) that predicts ICU deterioration events 2 hours earlier than traditional vitals monitors, with zero hallucinations.

---

## 7. Strategic Keywords (For PhD Application)
*   Free Energy Principle (FEP)
*   Neuro-Symbolic AI
*   Causal Representation Learning
*   Partially Observable Markov Decision Processes (POMDP)
*   Epistemic Uncertainty Minimization
