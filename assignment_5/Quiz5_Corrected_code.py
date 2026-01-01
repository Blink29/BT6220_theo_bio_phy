import numpy as np

Ps = 0.05850340171472938 #Put your steady state P value here
hill = 15 # Put your hill coefficient here
os_time = 12.86470252933751 #Put your period of oscillation here
errorbest = 1e5

# Target eigenvalues
eigvalues = np.array([
    0.004148939779142496 - 0.7046195015378401j, #Put your eigen values here
    0.004148939779155081 + 0.7046195015378411j,
    -2.167834498850709 - 0.7118370247814896j,
    -2.167834498850719 + 0.7118370247814889j
])

# Sort target eigenvalues for consistent comparison
eigvalues_sorted = np.sort_complex(eigvalues)

vbest = 0
wbest = 0
mubest = 0
sigbest = 0
epsbest = 0
lamdabest = 0
mat = None

def eigval(v, w, mu, sig, eps, lamda, hill, Ps):
    """
    Calculate eigenvalues of the Jacobian matrix
    
    System equations (with chi=0, kappa=0):
    dX/dτ = (Z^n(1-X) - μX)/v = φ
    dM/dτ = (1 - X - M)/w = ψ  
    dP/dτ = M - P - σ(P - λZ) = ξ
    dZ/dτ = ((P - θ + κ)Z - γ(Z^n(1-X) - μX))/ε = ζ
    
    Jacobian for variables (X, M, P, Z)
    """
    
    # Steady state values
    Zs = Ps / lamda
    Xs = (Zs)**hill / (mu + (Zs)**hill)
    Ms = 1 - Xs
    
    # Construct Jacobian matrix A for variables (X, M, P, Z)
    A = np.zeros((4, 4))
    
    # Row 1: ∂φ/∂(X,M,P,Z) where φ = (Z^n(1-X) - μX)/v
    A[0, 0] = (-Zs**hill -mu) / v
    A[0, 1] = 0
    A[0, 2] = 0
    A[0, 3] = (hill * (1 - Xs) * (Zs**(hill - 1))) / v
    
    # Row 2: ∂ψ/∂(X,M,P,Z) where ψ = (1 - X - M)/w
    A[1, 0] = -1 / w
    A[1, 1] = -1 / w
    A[1, 2] = 0
    A[1, 3] = 0
    
    # Row 3: ∂ξ/∂(X,M,P,Z) where ξ = M - P - σ(P - λZ)
    A[2, 0] = 0
    A[2, 1] = 1
    A[2, 2] = -1 - sig
    A[2, 3] = sig * lamda
    A[3, 0] = 0  
    A[3, 1] = 0
    A[3, 2] = 1 / eps 
    A[3, 3] = -lamda/eps 
    
    res = np.linalg.eigvals(A)
    return res

# Parameter search
iteration = 0
total_iterations = 10 * 10 * 10 * 10 * 10 * 10

for v in np.arange(1e-4, 1e-3 + 1e-4, 1e-4):
    for w in np.arange(1e-1, 1e-0 + 1e-1, 1e-1):
        for mu in np.arange(1e-5, 1e-4 + 1e-5, 1e-5):
            for sig in np.arange(1e-1, 1e-0 + 1e-1, 1e-1):
                for eps in np.arange(1e-1, 1e-0 + 1e-1, 1e-1):
                    for lamda in np.arange(1e-1, 1e-0 + 1e-1, 1e-1):
                        iteration += 1
                        
                        out = eigval(v, w, mu, sig, eps, lamda, hill, Ps)
                        
                        # Sort computed eigenvalues for proper comparison
                        out_sorted = np.sort_complex(out)
                        
                        # Calculate error as sum of squared absolute differences
                        error = np.sum(np.abs(eigvalues_sorted - out_sorted)**2)
                        
                        if error < errorbest:
                            errorbest = error
                            vbest = v
                            wbest = w
                            mubest = mu
                            sigbest = sig
                            epsbest = eps
                            lamdabest = lamda
                            mat = out

print(f"\nBest parameters found:")
print(f"v      = {vbest:.6f}")
print(f"w      = {wbest:.6f}")
print(f"mu     = {mubest:.6e}")
print(f"sigma  = {sigbest:.6f}")
print(f"epsilon= {epsbest:.6f}")
print(f"lambda = {lamdabest:.6f}")
print(f"\nBest error: {errorbest:.6e}")
print(f"\nResulting eigenvalues:")
for i, ev in enumerate(mat):
    print(f"  {i+1}: {ev}")
print(f"\nTarget eigenvalues:")
for i, ev in enumerate(eigvalues):
    print(f"  {i+1}: {ev}")