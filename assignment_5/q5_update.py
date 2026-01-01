import numpy as np
import itertools
import time
from multiprocessing import Pool, cpu_count
from scipy.signal import find_peaks
from scipy.optimize import newton
from tqdm import tqdm
import warnings
import numba

# --- System & Simulation Constants ---
N = 6                # Hill coefficient
DT = 1e-3            # Euler step size
NEWTON_TOLERANCE = 1e-4     # Tolerance for Newton's algorithm

# --- Oscillation Simulation Constants ---
MAX_T_OSC = 60           # Total simulation time (in gen. times)
TRANSIENT_T_OSC = 20     # Time to discard for transient (in gen. times)
NUM_STEPS_OSC = int(MAX_T_OSC / DT)
TRANSIENT_STEPS_OSC = int(TRANSIENT_T_OSC / DT)
PEAK_MIN_DIST = int(5 / DT) # Min steps between peaks (5 gen. times)

# --- Step-Response Simulation Constants ---
MAX_T_STEP = 5.0 # Max time for step response (longest target is ~2.04)
NUM_STEPS_STEP = int(MAX_T_STEP / DT)

# --- Target Values for SSE Calculation ---
TARGET_P_S = 0.1183393370296033
TARGET_PERIOD = 11.02515809868438
TARGET_EIGS = np.array([
    0.001192455660702881 + 0.82218506097759j,
    0.001192455660727141 - 0.822185060977613j,
    -1.798706231891139 + 0.8343089798694505j,
    -1.798706231891169 - 0.8343089798694754j
])
TARGET_EIGS_SORTED = np.sort(TARGET_EIGS)
TARGET_EIGS_NORM = np.sum(np.abs(TARGET_EIGS_SORTED)**2)

# --- Target Response Times Data ---
R_VALUES = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
TARGET_TAU_P = np.array([
    0.2106334759697888, 0.3044086536275715, 0.3808714907946866, 0.447235462675579,
    0.5078286543929155, 0.5640937609875851, 0.6189161725413658, 0.6694104989724795
])
TARGET_TAU_Z = np.array([
    0.8584035493289338, 1.126744826934281, 1.328722132658736, 1.500402842524517,
    1.651885821817841, 1.790384545743166, 1.920227099423159, 2.042856177898707
])
# Pre-calculate normalization constants for SSE
TARGET_TAU_P_NORM = np.sum(TARGET_TAU_P**2)
TARGET_TAU_Z_NORM = np.sum(TARGET_TAU_Z**2)

# --- Helper Functions for Newton's Solver ---
# (These are C-based, no Numba needed)
def steady_state_func(P_s, mu, lambda_val, n):
    if P_s <= 0: return mu
    try:
        return mu * (1 - P_s) - P_s * (P_s / lambda_val)**n
    except (OverflowError, ZeroDivisionError, ValueError):
        return np.inf

def steady_state_func_prime(P_s, mu, lambda_val, n):
    if P_s < 0: P_s = 0.0
    try:
        return -mu - ((n + 1) * (P_s**n)) / (lambda_val**n)
    except (OverflowError, ZeroDivisionError, ValueError):
        return -np.inf

# --- JIT-Compiled Simulation Functions ---

@numba.jit(nopython=True, cache=True)
def run_oscillation_simulation(X_s, M_s, P_s, Z_s, v, mu, w, sigma, epsilon, lambda_val, n, dt, num_steps):
    """
    Simulation 1: Perturb from steady state and check for oscillations
    with transcription I=1.
    """
    P_series = np.zeros(num_steps)
    X, M, Z = X_s, M_s, Z_s
    P = P_s * 1.01 # 1% perturbation

    for i in range(num_steps):
        dX_dt = (Z**n * (1 - X) - mu * X) / v
        dM_dt = (1 - X - M) / w  # I=1
        dP_dt = M - P - sigma * (P - lambda_val * Z)
        dZ_dt = (P - lambda_val * Z) / epsilon
        
        X += dX_dt * dt
        M += dM_dt * dt
        P += dP_dt * dt
        Z += dZ_dt * dt
        P_series[i] = P
        
        if not np.isfinite(P) or P > 1e6:
            return np.full(num_steps, np.inf)
    return P_series

@numba.jit(nopython=True, cache=True)
def run_step_response_simulation(X_s, M_s, P_s, Z_s, v, mu, w, sigma, epsilon, lambda_val, n, dt, num_steps, r_values):
    """
    Simulation 2: Start at steady state and apply a step-down
    of transcription (I=0) and measure response times.
    """
    num_r_values = len(r_values)
    tau_P_computed = np.full(num_r_values, np.nan)
    tau_Z_computed = np.full(num_r_values, np.nan)
    
    # Target levels for P and Z
    target_P_levels = P_s * (1.0 - r_values)
    target_Z_levels = Z_s * (1.0 - r_values)
    
    p_r_idx = 0 # Current r-value index for P
    z_r_idx = 0 # Current r-value index for Z
    
    X, M, P, Z = X_s, M_s, P_s, Z_s

    for i in range(num_steps):
        # Check if all times have been found
        if p_r_idx >= num_r_values and z_r_idx >= num_r_values:
            break
            
        dX_dt = (Z**n * (1 - X) - mu * X) / v
        dM_dt = (0 - X - M) / w  # I=0 (Step-down)
        dP_dt = M - P - sigma * (P - lambda_val * Z)
        dZ_dt = (P - lambda_val * Z) / epsilon
        
        X += dX_dt * dt
        M += dM_dt * dt
        P += dP_dt * dt
        Z += dZ_dt * dt
        
        current_time = (i + 1) * dt
        
        # Check P response times
        while p_r_idx < num_r_values and P <= target_P_levels[p_r_idx]:
            tau_P_computed[p_r_idx] = current_time
            p_r_idx += 1
            
        # Check Z response times
        while z_r_idx < num_r_values and Z <= target_Z_levels[z_r_idx]:
            tau_Z_computed[z_r_idx] = current_time
            z_r_idx += 1
            
        if not np.isfinite(P):
            # Simulation went unstable, return incomplete arrays
            return tau_P_computed, tau_Z_computed
            
    return tau_P_computed, tau_Z_computed

# --- Main Worker Function (Wrapper) ---
def evaluate_params(params):
    """
    Worker function to evaluate a single parameter set.
    """
    v, mu, w, sigma, epsilon, lambda_val = params
    n = N
    
    # --- 1. STEADY STATE SSE (Numerical Method) ---
    try:
        P_s_computed = newton(
            steady_state_func, x0=0.1, fprime=steady_state_func_prime,
            args=(mu, lambda_val, n), tol=NEWTON_TOLERANCE, maxiter=50
        )
        if not np.isfinite(P_s_computed) or P_s_computed <= 0 or P_s_computed >= 1:
            return (1e10, params)
    except (RuntimeError, OverflowError, ZeroDivisionError, ValueError):
        return (1e10, params) 
    
    sse_steady = (P_s_computed - TARGET_P_S)**2
    norm_sse_steady = sse_steady / (TARGET_P_S**2)

    # --- 2. EIGENVALUE SSE ---
    P_s = P_s_computed
    Z_s = P_s / lambda_val
    M_s = P_s
    X_s = 1 - P_s

    J = np.zeros((4, 4))
    try:
        J[0, 0] = (-Z_s**n - mu) / v
        J[0, 3] = (n * (Z_s**(n - 1)) * (1 - X_s)) / v
        J[1, 0] = -1 / w
        J[1, 1] = -1 / w
        J[2, 1] = 1
        J[2, 2] = -(1 + sigma)
        J[2, 3] = sigma * lambda_val
        J[3, 2] = 1 / epsilon
        J[3, 3] = -lambda_val / epsilon
        
        eigs = np.linalg.eigvals(J)
        
        if not np.any(eigs.real > 0):
            return (1e8, params) # Penalize: Not an oscillator

        eigs_sorted = np.sort(eigs)
        sse_eigs = np.sum(np.abs(eigs_sorted - TARGET_EIGS_SORTED)**2)
        norm_sse_eigs = sse_eigs / TARGET_EIGS_NORM
        
    except (np.linalg.LinAlgError, OverflowError, ZeroDivisionError, ValueError):
        return (1e9, params)

    # --- 3. PERIOD OF OSCILLATION SSE ---
    P_series = run_oscillation_simulation(
        X_s, M_s, P_s, Z_s,
        v, mu, w, sigma, epsilon, lambda_val,
        n, DT, NUM_STEPS_OSC
    )

    if not np.isfinite(P_series[NUM_STEPS_OSC - 1]):
        return (1e7, params) # Penalize: Unstable/Overflow

    P_series_stable = P_series[TRANSIENT_STEPS_OSC:]
    peaks, _ = find_peaks(P_series_stable, distance=PEAK_MIN_DIST)
    
    if len(peaks) < 2:
        return (1e6, params) # Penalize: Not oscillating
        
    peak_times = (TRANSIENT_STEPS_OSC + peaks) * DT
    periods = np.diff(peak_times)
    computed_period = np.mean(periods)

    sse_period = (computed_period - TARGET_PERIOD)**2
    norm_sse_period = sse_period / (TARGET_PERIOD**2)

    # --- 4. RESPONSE TIME SSE ---
    tau_P_comp, tau_Z_comp = run_step_response_simulation(
        X_s, M_s, P_s, Z_s,
        v, mu, w, sigma, epsilon, lambda_val,
        n, DT, NUM_STEPS_STEP, R_VALUES
    )

    # Check if simulation failed to find all response times
    if np.any(np.isnan(tau_P_comp)) or np.any(np.isnan(tau_Z_comp)):
        return (1e5, params) # Penalize: Step response failed or too slow

    sse_resp_P = np.sum((tau_P_comp - TARGET_TAU_P)**2)
    sse_resp_Z = np.sum((tau_Z_comp - TARGET_TAU_Z)**2)
    
    norm_sse_resp_P = sse_resp_P / TARGET_TAU_P_NORM
    norm_sse_resp_Z = sse_resp_Z / TARGET_TAU_Z_NORM

    # --- 5. TOTAL SSE ---
    total_sse = norm_sse_steady + norm_sse_eigs + norm_sse_period + norm_sse_resp_P + norm_sse_resp_Z
    
    return (total_sse, params)


def main():
    """
    Main function to set up and run the multiprocessing grid search.
    """
    # Define the parameter search space
    v_space = np.linspace(1e-4, 1e-3, 10)
    mu_space = np.linspace(1e-5, 1e-4, 10)
    w_space = np.linspace(0.1, 1.0, 10)
    sigma_space = np.linspace(0.1, 1.0, 10)
    epsilon_space = np.linspace(0.1, 1.0, 10)
    lambda_space = np.linspace(0.1, 1.0, 10)

    param_grid = list(itertools.product(
        v_space, mu_space, w_space, sigma_space, epsilon_space, lambda_space
    ))
    
    total_combinations = len(param_grid)
    print(f"--- Oscillator Parameter Grid Search (Full SSE) ---")
    print(f"Total parameter sets to evaluate: {total_combinations:,}")
    
    num_cores = cpu_count()
    print(f"Starting search using {num_cores} CPU cores...")
    print("Numba will compile simulation functions for each worker...")
    
    start_time = time.time()
    
    with Pool(processes=num_cores) as pool:
        results = list(tqdm(pool.imap(evaluate_params, param_grid), total=total_combinations))

    end_time = time.time()
    print(f"\nSearch completed in {end_time - start_time:.2f} seconds.")

    valid_results = [r for r in results if r is not None and np.isfinite(r[0])]
    
    if not valid_results:
        print("No valid results found. All parameter sets may have been unstable.")
        return

    best_result = min(valid_results, key=lambda x: [0])
    best_sse, best_params = best_result
    
    print("\n--- Best Parameter Set Found ---")
    print(f"Lowest SSE: {best_sse}")
    
    param_names = ['v', 'mu', 'w', 'sigma', 'epsilon', 'lambda']
    for name, val in zip(param_names, best_params):
        print(f"  {name: <8}: {val:.6e}")

if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    main()
