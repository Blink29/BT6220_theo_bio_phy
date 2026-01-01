import numpy as np
import time
from itertools import permutations
# --- Target Data (From User Prompt) ---
Ps = 0.2391717500457465 # Steady state P value
hill = 18 # Hill coefficient
# Target eigenvalues (unchanged)
eigvalues_target = np.array([
0.0001153633345949722 - 0.6136326443527899j,
0.0001153633345917637 + 0.6136326443527902j,
-2.250733134126166 - 0.6108989081484955j,
-2.250733134126179 + 0.6108989081484957j
], dtype=complex)
# --- Vectorized Parameter Search ---
print("Starting grid search (fully vectorized)...")
print("Building 1,000,000-point parameter grid...")
start_time = time.time()
# 1. Create 1D parameter spaces (same as your original)
v_space = np.linspace(1e-4, 1e-3, 10)
w_space = np.linspace(1e-1, 1e-0, 10)
mu_space = np.linspace(1e-5, 1e-4, 10)
sig_space = np.linspace(1e-1, 1e-0, 10)
eps_space = np.linspace(1e-1, 1e-0, 10)
lamda_space = np.linspace(1e-1, 1e-0, 10)
param_spaces = [v_space, w_space, mu_space, sig_space, eps_space, lamda_space]
# 2. Build 6D grids
v, w, mu, sig, eps, lamda = np.meshgrid(*param_spaces, indexing='ij')
grid_shape = v.shape # (10,10,10,10,10,10)
# 3. Steady-state computations (same as before)
with np.errstate(divide='ignore', invalid='ignore'):
    Zs = Ps / lamda
    Zs_hill = Zs**hill
    Xs = Zs_hill / (mu + Zs_hill)
    valid_mask = (Xs > 0) & (Xs < 1) & np.isfinite(Xs)
# 4. Construct Jacobian A (...,4,4)
A = np.zeros(grid_shape + (4, 4))
with np.errstate(divide='ignore', invalid='ignore'):
    Zs_hill_minus_1 = Zs**(hill - 1)
    A[..., 0, 0] = (-Zs_hill - mu) / v
    A[..., 0, 3] = (hill * (1 - Xs) * Zs_hill_minus_1) / v
    A[..., 1, 0] = -1 / w
    A[..., 1, 1] = -1 / w
    A[..., 2, 1] = 1.0
    A[..., 2, 2] = -1 - sig
    A[..., 2, 3] = sig * lamda
    A[..., 3, 2] = 1 / eps
    A[..., 3, 3] = -lamda / eps
# 5. Compute eigenvalues for all matrices
print("Calculating 1,000,000 eigenvalue sets...")
eigs = np.linalg.eigvals(A) # shape: (10,10,10,10,10,10,4)
# 6. Compare against target with best permutation
print("Finding best fit using permutation matching...")
# Build all 24 permutations of the target eigenvalues into an array (24,4)
perm_targets = np.array(list(permutations(eigvalues_target))) # shape (24,4)
# Expand dimensions to enable broadcasting:
# eigs[..., None, :] -> shape (..., 1, 4)
# perm_targets[None, ...] -> shape (1, 24, 4)
# difference -> shape (..., 24, 4)
diff = eigs[..., None, :] - perm_targets[None, ...] # broadcasted diff
sse_per_perm = np.sum(np.abs(diff)**2, axis=-1) # shape (..., 24)
# Now the minimal SSE across permutations for each grid point:
error_grid = np.min(sse_per_perm, axis=-1) # shape (10,10,10,10,10,10)
# Mask invalid states
error_grid[~valid_mask] = np.inf
# 7. Find the minimum error and corresponding permutation / params
min_error = np.min(error_grid)
if not np.isfinite(min_error):
    print("\nNo valid parameter set found.")
else:
    best_indices = np.unravel_index(np.argmin(error_grid), error_grid.shape)
    best_params = {
        'v': v_space[best_indices[0]],
        'w': w_space[best_indices[1]],
        'mu': mu_space[best_indices[2]],
        'sigma': sig_space[best_indices[3]],
        'epsilon': eps_space[best_indices[4]],
        'lambda': lamda_space[best_indices[5]]
}
# find which permutation gave the minimum for that grid point
sse_at_best = sse_per_perm[best_indices] # shape (24,)
best_perm_index = np.argmin(sse_at_best)
best_perm = perm_targets[best_perm_index]
best_mat_eigs = eigs[best_indices] # the computed eigenvalues (unordered)
end_time = time.time()
print(f"\nSearch completed in {end_time - start_time:.4f} seconds.")
print("\nBest parameters found:")
for k, vval in best_params.items():
    if k in ('mu',):
        print(f"{k:8s} = {vval:.6e}")
    else:
        print(f"{k:8s} = {vval:.6f}")
print(f"\nBest error (min SSE over permutations): {min_error:.6e}")
print(f"Permutation index that matched best: {best_perm_index} (0..23)")
print("\nComputed eigenvalues (np.linalg.eig returned):")
for i, ev in enumerate(best_mat_eigs):
    print(f" ev[{i}] = {ev}")
print("\nBest-matching ordering of target eigenvalues (perm):")
for i, ev in enumerate(best_perm):
    print(f" target_perm[{i}] = {ev}")