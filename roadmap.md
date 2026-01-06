# Project Breakdown: The "Thinking" Doctor AI

## 1. What IS this? (Simple Explanation)
Imagine two doctors:
*   **Doctor A (ChatGPT/Transformers):** Reads a patient's file and immediately yells "SEPSIS!" because it saw similar words in a textbook. It doesn't double-check. It's a **Pattern Matcher**.
*   **Doctor B (Our AI - Active Inference):** Reads the file, thinks *"Hmm, fever is high, but blood pressure is normal. I am confused. I shouldn't guess yet."* It then orders a specific test to be sure. It simulates the future. It's a **Reasoning Agent**.

We are building **Doctor B**.

## 2. Why is this PhD level?
*   **Novelty:** Everyone is using Deep Learning (Doctor A). You are fixing Deep Learning's biggest flaw: "Overconfidence" (Hallucination).
*   **Method:** You are using **Active Inference** (Free Energy Principle), which is how the human brain actually works.

## 3. The Execution Plan (How we will finish it)

### Phase 1: The "Digital Patient" (Environment)
*   Since we can't test on real humans yet, we will code a **Patient Simulator**.
*   It generates patients who *gradually* get sick (fever rises, BP drops).
*   **Goal:** Give our AI a playground to practice in.

### Phase 2: The "Brain" (The World Model)
*   We code the AI's "Medical Knowledge".
*   It learns rules like: `Infection -> High Fever -> Low BP`.
*   This is the "Mental Model" the AI uses to simulate the future.

### Phase 3: The "Agent" (The Decision Maker)
*   This is the core loop.
*   **Step A:** Observe Vitals.
*   **Step B (Inference):** "Do I know what's wrong?" (Calculate Uncertainty).
*   **Step C (Action):** If unsure -> Order Lab Test. If sure -> Give Medicine.
*   **Goal:** Prove that this Agent makes **safer** decisions than a standard Neural Network.

### Phase 4: The Thesis (Proof)
*   We run 1000 simulations.
*   We show graphs: "Our AI saved more patients because it asked the right questions early."
