import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Load the input data: tau, S, P
data = pd.read_csv('tau_S_P.csv')


tau_exp = data['tau'].values
S_exp = data['S'].values
P_exp = data['P'].values


def mmkinetics_sim(eta, eps, kappa, dtau, tau_points):
    Xtau = 0.0
    Ptau = 0.0
    Stau = 1.0
    Etau = 1.0
    tau_sim = 0.0
    tau_vals = [0.0]
    S_vals = [Stau]
    P_vals = [Ptau]
    while tau_sim < 8:  
        dX = ((1 - Xtau) * (1 - eps * Xtau - Ptau) - (eta + kappa) * Xtau) / eta
        Xtau += dtau * dX
        Ptau += dtau * eps * Xtau
        Etau = 1 - Xtau
        Stau = 1 - eps * Xtau - Ptau
        tau_sim += dtau
        Xtau = max(Xtau, 0)
        Stau = max(Stau, 0)
        Ptau = min(max(Ptau, 0), 1)
        tau_vals.append(tau_sim)
        S_vals.append(Stau)
        P_vals.append(Ptau)
    S_interp = np.interp(tau_points, tau_vals, S_vals)
    P_interp = np.interp(tau_points, tau_vals, P_vals)
    return np.stack([tau_points, S_interp, P_interp], axis=1)


# Define loss function to fit S and P simultaneously against experiment values
def loss(params):
    eta, eps, kappa = params
    dtau = 0.1
    sim = mmkinetics_sim(eta, eps, kappa, dtau, tau_exp)
    S_sim = sim[:, 1]   # S
    P_sim = sim[:, 2]   # P
    # Use mean squared error
    err_s = np.mean((S_sim - S_exp) ** 2)
    err_p = np.mean((P_sim - P_exp) ** 2)
    return err_s + err_p


scan_range = np.arange(0.1, 1.5 + 0.05, 0.05)

results = []
best_loss = np.inf
best_params = None


for eta in scan_range:
    for eps in scan_range:
        for kappa in scan_range:
            l = loss([eta, eps, kappa])
            results.append({'eta': eta, 'eps': eps, 'kappa': kappa, 'loss': l})
            if l < best_loss:
                best_loss = l
                best_params = (eta, eps, kappa)


print("Most probable parameters (min loss):")
print("eta =", best_params[0])
print("eps =", best_params[1])
print("kappa =", best_params[2])


scan_df = pd.DataFrame(results)
scan_df.to_csv('parameter_scan_results.csv', index=False)
from scipy.integrate import simpson

def arc_length(eta, eps, kappa, dtau, tau_start, tau_end):
    tau_dense = np.arange(tau_start, tau_end + dtau, dtau)
    sim = mmkinetics_sim(eta, eps, kappa, dtau, tau_dense)
    tau_vals = sim[:, 0]
    S_vals = sim[:, 1]
    P_vals = sim[:, 2]
    dS = np.gradient(S_vals, tau_vals)
    dP = np.gradient(P_vals, tau_vals)
    integrand = np.sqrt(dS**2 + dP**2)
    arc_len = simpson(integrand, x=tau_vals)
    return arc_len


arc_len = arc_length(best_params[0], best_params[1], best_params[2], 0.1, 0.1, 4.5)
print("Arc length from tau=0.1 to tau=4.5:", arc_len)

