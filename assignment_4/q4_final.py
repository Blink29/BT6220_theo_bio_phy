import numpy as np
from scipy.optimize import fsolve
import sys
import time # To show start/end times

# --- 1. DEFINE DATA AND PARAMETER SPACE ---

# The 21x5 data table of response times you provided
target_data = np.array([
    [0.164467, 0.339033, 0.506386, 0.688166, 0.936309],
    [0.196207, 0.392413, 0.571307, 0.761743, 1.00267],
    [0.222175, 0.438579, 0.6319, 0.830992, 1.07337],
    [0.245258, 0.48186, 0.686723, 0.895914, 1.14406],
    [0.266899, 0.51937, 0.737217, 0.956507, 1.21331],
    [0.287096, 0.55688, 0.786269, 1.01566, 1.27967],
    [0.305851, 0.590062, 0.830992, 1.07192, 1.34603],
    [0.323164, 0.623244, 0.875716, 1.1253, 1.40807],
    [0.340476, 0.653541, 0.917554, 1.17724, 1.47011],
    [0.356346, 0.683837, 0.957951, 1.22773, 1.53071],
    [0.372215, 0.711249, 0.996902, 1.27534, 1.58841],
    [0.386642, 0.740103, 1.03441, 1.32295, 1.64612],
    [0.401069, 0.766071, 1.07048, 1.36912, 1.70238],
    [0.415496, 0.79204, 1.10655, 1.41384, 1.7572],
    [0.42848, 0.818008, 1.14117, 1.45856, 1.81202],
    [0.441465, 0.842534, 1.1758, 1.50185, 1.8654],
    [0.454449, 0.865617, 1.20898, 1.54368, 1.91734],
    [0.46599, 0.890143, 1.24216, 1.58552, 1.96928],
    [0.478975, 0.913226, 1.2739, 1.62736, 2.01977],
    [0.490516, 0.934866, 1.30564, 1.66776, 2.07027],
    [0.502058, 0.95795, 1.33738, 1.70671, 2.12076]
])

# Row and column parameter values from the prompt
w_values = np.round(np.arange(0.1, 1.101, 0.05), 2) # ROWS
r_values = np.array([0.1, 0.3, 0.5, 0.7, 0.9])     # COLUMNS

# Search space from HINT
v_space = np.arange(1e-4, 1.001e-3, 1e-4)
mu_space = np.arange(1e-3, 1.001e-2, 1e-3)
sigma_space = np.arange(1, 11, 1)
h_space = np.arange(1, 11, 1) # Hill coefficient

# Simulation constants from prompt
DELTA_TAU = 0.001    # dt = 0.001
NEWTON_TOL = 1e-4    # tol = 10e-4

# --- 2. DEFINE THE SIMULATION FUNCTIONS (Translated from your code) ---

def find_steady_state_p(mu, hill, tol):
    """
    Python equivalent of your psteadystate(mu, hill, tol)
    It solves the steady-state equation for pt:
    pt * (mu + pt^hill) - mu = 0
    """
    def equation_to_solve(p):
        if p < 0: p = 0
        return p * (mu + p**hill) - mu
    
    # Use fsolve (Newton's method) to find the root
    p_ss = fsolve(equation_to_solve, 1.0, xtol=NEWTON_TOL)[0]
    return p_ss if p_ss > 0 else 0

def calculate_response_times_new(v, w, mu, sigma, hill, dt, tol, r_array):
    """
    Python equivalent of your responsetimeneg(...) function.
    It simulates the RISE time from 0 to fractions 'r_array' of steady state.
    It returns an array of 5 time values (one for each column).
    """
    # 1. Get steady state protein level
    try:
        ps = find_steady_state_p(mu, hill, tol)
    except Exception:
        return np.full_like(r_array, np.inf) # Return infinite error if solver fails

    if ps == 0:
        return np.zeros_like(r_array) # 0 time if steady state is 0

    # 2. Initialize simulation variables (as in your function)
    xt, mt, pt, tau = 0.0, 0.0, 0.0, 0.0
    
    q = 0 # Current 'r' index (0-based)
    ret_times = np.zeros_like(r_array)
    max_time = 50.0 # Failsafe to prevent infinite loops

    # 3. Run Euler integration loop
    while q < len(r_array) and tau < max_time:
        # These are your equations, translated directly
        xt_dt = (((1 - xt) * (pt**hill) - mu * xt) / v)
        mt_dt = (1 - xt - mt) / w
        pt_dt = (mt - pt - sigma * ((1 - xt) * (pt**hill) - mu * xt))
        
        xt = xt + xt_dt * dt
        mt = mt + mt_dt * dt
        pt = pt + pt_dt * dt
        tau = tau + dt
        
        # Check condition (optmp == 1 from your code)
        if pt >= r_array[q] * ps:
            ret_times[q] = tau / np.log(2) # Store time in generation units
            q = q + 1 # Move to the next 'r' fraction
            
    # If loop finished early (max_time), fill remaining times with Inf
    if q < len(r_array):
        ret_times[q:] = np.inf
        
    return ret_times

# --- 3. RUN THE BRUTE-FORCE SEARCH ---

print("Starting 10,000-combination parameter search (using YOUR model)...")
print(f"Total loops: {len(v_space)} (v) * {len(mu_space)} (mu) * {len(sigma_space)} (sigma) * {len(h_space)} (h) = {len(v_space)*len(mu_space)*len(sigma_space)*len(h_space)}")
start_time = time.time()

min_global_sse = np.inf
best_params = {}

# Main loop
v_count = 0
for v in v_space:
    v_count += 1
    print(f"\nTesting v loop {v_count} / {len(v_space)} (v = {v:.1e})...")
    sys.stdout.flush() 
    
    mu_count = 0
    for mu in mu_space:
        mu_count += 1
        print(f"  Testing mu loop {mu_count} / {len(mu_space)} (mu = {mu:.1e})... ", end="")
        sys.stdout.flush()
        
        for sigma in sigma_space:
            current_sse = 0.0  # Initialize current_sse
            print(f"Testing sigma = {sigma}")  # Debugging statement
            print("Current SSE before testing sigma:", current_sse)  # Debugging statement
            
            for h in h_space:
                current_sse = 0.0
                
                # Loop over ROWS (w_values)
                for i, w in enumerate(w_values):
                    # Simulate all 5 columns at once
                    simulated_times_row = calculate_response_times_new(
                        v, w, mu, sigma, h, DELTA_TAU, NEWTON_TOL, r_values
                    )
                    
                    # Get the target data for this row
                    target_times_row = target_data[i, :]
                    
                    # Calculate Sum of Squared Errors for this row
                    current_sse += np.sum((simulated_times_row - target_times_row)**2)
                    
                    # Optimization: stop if error is already worse
                    if current_sse > min_global_sse:
                        break
                
                # Check if this param set is the new best
                if current_sse < min_global_sse:
                    min_global_sse = current_sse
                    best_params = {'v': v, 'mu': mu, 'sigma': int(sigma), 'h': int(h)}
                    
                    print(f"\n*** New best found! *** SSE: {min_global_sse:.6f}")
                    print(f"Params: {best_params}")
                    print(f"  ...resuming search for mu={mu:.1e}...") 
                    sys.stdout.flush()
        
        print() # Newline after all 'sigma' loops are done

end_time = time.time()
print("\n--- Search Complete ---")
print(f"Total time taken: {end_time - start_time:.2f} seconds")
print(f"The best-fit parameters are:")
print(best_params)
print(f"With a final Sum of Squared Error (SSE) of: {min_global_sse}")