import numpy as np
import itertools

# --- Configuration ---
COMPLEXITY = 8

# --- Full Dataset (25 points for Radius of Gyration) ---
sarw1_full = [
    (4, 4, 3), (5, 5, 4), (6, 4, 5), (5, 3, 6), (4, 2, 7),
    (3, 1, 6), (2, 2, 5), (1, 3, 6), (0, 4, 5), (1, 5, 4),
    (2, 6, 3), (1, 5, 2), (2, 4, 1), (1, 3, 2), (0, 4, 3),
    (1, 3, 4), (0, 2, 5), (1, 1, 6), (2, 2, 7), (3, 3, 6),
    (4, 4, 5), (3, 5, 4), (2, 6, 5), (3, 5, 6), (2, 4, 5)
]

sarw2_full = [
    (6, 4, 7), (5, 5, 6), (6, 4, 5), (5, 3, 4), (4, 4, 5),
    (5, 3, 6), (6, 2, 7), (5, 1, 6), (4, 2, 7), (3, 1, 6),
    (4, 2, 5), (3, 1, 4), (2, 2, 3), (3, 1, 2), (4, 2, 1),
    (5, 3, 2), (4, 4, 1), (5, 3, 0), (6, 2, 1), (5, 1, 2),
    (6, 0, 1), (5, 1, 0), (4, 0, 1), (3, 1, 0), (2, 2, 1)
]

CONTACT_THRESHOLD = 1.05  # Distance threshold to consider a contact

# --- Step 1: Generate Sequences and Complements Dynamically ---
base_motif = "AGCT"
# This repeats the motif enough times and then slices it to the correct complexity.
sequence_str = (base_motif * (COMPLEXITY // len(base_motif) + 1))[:COMPLEXITY]
FIXED_SEQUENCE_1 = list(sequence_str)

complement_map = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
FIXED_SEQUENCE_2 = [complement_map[base] for base in FIXED_SEQUENCE_1]

# --- Step 2: Calculate Radius of Gyration using all 25 points ---
center_of_mass1 = np.mean(sarw1_full, axis=0)
Rg1 = np.sqrt(np.sum(np.square(np.array(sarw1_full) - center_of_mass1)) / len(sarw1_full))

center_of_mass2 = np.mean(sarw2_full, axis=0)
Rg2 = np.sqrt(np.sum(np.square(np.array(sarw2_full) - center_of_mass2)) / len(sarw2_full))

# --- Step 3: Prepare data for Contact Analysis (truncating based on complexity) ---
num_points_for_contacts = (len(sarw1_full) // COMPLEXITY) * COMPLEXITY
sarw1_chains = np.array(sarw1_full[:num_points_for_contacts]).reshape(-1, COMPLEXITY, 3)
sarw2_chains = np.array(sarw2_full[:num_points_for_contacts]).reshape(-1, COMPLEXITY, 3)

# --- Step 4: Analyze contacts ---
correct_contacts = 0
incorrect_contacts = 0
trap_correct_contacts = 0

print(f"Analyzing contacts for COMPLEXITY = {COMPLEXITY}...")
print(f"Using sequence {''.join(FIXED_SEQUENCE_1)}...")

for chain1 in sarw1_chains:
    for chain2 in sarw2_chains:
        for i in range(COMPLEXITY):
            for j in range(COMPLEXITY):
                distance = np.linalg.norm(chain1[i] - chain2[j])
                if distance < CONTACT_THRESHOLD:
                    base1 = FIXED_SEQUENCE_1[i]
                    base2 = FIXED_SEQUENCE_2[j]
                    
                    if complement_map[base1] == base2:
                        if i == j:
                            correct_contacts += 1
                        else:
                            trap_correct_contacts += 1
                    else:
                        incorrect_contacts += 1

# --- Display Final Results ---
print("\n--- Analysis Complete ---")
print(f"Radius of Gyration for SARW 1 (all 25 points): {Rg1:.4f}")
print(f"Radius of Gyration for SARW 2 (all 25 points): {Rg2:.4f}")
print("-" * 35)
print(f"Contact Analysis (using {num_points_for_contacts} points):")
print(f"  -> Assumed Sequence for SARW 1: {''.join(FIXED_SEQUENCE_1)}")
print(f"  -> Assumed Sequence for SARW 2: {''.join(FIXED_SEQUENCE_2)}")
print("-" * 35)
print(f"Number of Correct Contacts: {correct_contacts}")
print(f"Number of Incorrect Contacts: {incorrect_contacts}")
print(f"Number of Trap Correct Contacts: {trap_correct_contacts}")