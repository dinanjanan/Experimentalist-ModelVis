import numpy as np

dV = 0.006
kB = 8.617333262145e-5 
e = 1
# kT = consts.k * 10
T = 10


def lockin_2nd_harmonic(V, G, Vmod):
    """
    Compute 2nd harmonic lock-in signal from dI/dV = G(V)

    Parameters:
        V     : voltage array (uniform spacing)
        G     : dI/dV evaluated on V
        Vmod  : modulation amplitude (PEAK, not RMS)

    Returns:
        S2    : 2nd harmonic signal (proportional to d²I/dV²)
    """
    # return G
    # dV = V[1] - V[0]
    S2 = np.zeros_like(G)

    # integration grid in angle space
    theta = np.linspace(0, 2*np.pi, 200)
    sin_t = np.sin(theta)
    weight = np.cos(2*theta)

    for i, V0 in enumerate(V):
        V_shifted = V0 + Vmod * sin_t
        G_interp = np.interp(V_shifted, V, G)
        S2[i] = np.trapezoid(G_interp * weight, theta)

    # normalization
    S2 *= (1/np.pi)

    return S2

# ---------- helper functions ----------
def safe_tanh(x):
    """Numerically stable tanh"""
    return np.tanh(np.clip(x, -50, 50))

def F_function(E, T, E_0):
        """
        F function for impurity scattering (Eq. 17 approximation)
        """
        numerator = np.log(1 + E_0/(kB*T + E))
        denominator = 1 - (kB*T)/(E_0 + 0.4*E) + 12*(kB*T)**2/(E_0 + 2.4*E)**2
        return numerator / denominator

# ---------- main conductance ----------
def G_impurity(x, T, Delta, A, B1, B2, B3, beta, E0):
    
    # choose F
    F = F_function
    
    # dimensionless arguments
    V = np.abs(x)
    x_plus  = (Delta + e*V) / (2 * kB * T)
    x_minus = (Delta - e*V) / (2 * kB * T)
    
    t_plus  = safe_tanh(x_plus)
    t_minus = safe_tanh(x_minus)
    
    # ---- G^(2)
    G2 = A * (t_plus + t_minus)
    
    # ---- G^(3)
    G3_1 = B1 * (t_plus + t_minus) * F(np.abs(e*V), T, E0)
    G3_2 = B2 * (1 - beta * t_plus) * F(np.abs(e*V + Delta), T, E0)
    G3_3 = B3 * (1 + beta * t_minus) * F(np.abs(e*V - Delta), T, E0)
    
    G = G2 + G3_1 + G3_2 + G3_3

    return G

def G_impurity_acc(x, T, Delta, A, B1, C, beta, E0):
    
    # choose F
    F = F_function
    
    # dimensionless arguments
    V = np.abs(x)
    x_plus  = (Delta + e*V) / (2 * kB * T)
    x_minus = (Delta - e*V) / (2 * kB * T)
    
    t_plus  = safe_tanh(x_plus)
    t_minus = safe_tanh(x_minus)
    
    # ---- G^(2)
    G2 = A * (t_plus + t_minus)
    
    # ---- G^(3)
    G3_1 = C * (1 - beta + B1/2 * (t_plus + t_minus)) * F(np.abs(e*V), T, E0)
    G3_2 = C/2 * (1 + beta + B1 * t_plus) * F(np.abs(e*V + Delta), T, E0)
    G3_3 = C/2 * (1 + beta + B1 * t_minus) * F(np.abs(e*V - Delta), T, E0)
    
    G = G2 + G3_1 + G3_2 + G3_3

    return G

def G_impurity_AppShen(x, Delta, a2, a3, S, M, M2):
    # choose F
    F = F_function
    
    # dimensionless arguments
    V = np.abs(x)
    x_plus  = (Delta + e*V) / (2 * kB * T)
    x_minus = (Delta - e*V) / (2 * kB * T)
    
    t_plus  = safe_tanh(x_plus)
    t_minus = safe_tanh(x_minus)

    # S = 3/2
    # M = -S
    # M2 = M**2
    E0 = 100e-3
    
    # ---- G^(2)
    G2 = a2 * (S*(S + 1) + M/2 *(t_plus + t_minus))
    
    # ---- G^(3)
    G3_1 = a3 * (S*(S + 1) - M2 + M/2 * (t_plus + t_minus)) * F(np.abs(e*V), T, E0)
    G3_2 = a3/2 * (S*(S + 1) + M2 + M * t_plus) * F(np.abs(e*V + Delta), T, E0)
    G3_3 = a3/2 * (S*(S + 1) + M2 + M * t_minus) * F(np.abs(e*V - Delta), T, E0)
    
    G = G2 + G3_1 + G3_2 + G3_3

    return G


def fermi_derivative_array(omega, V, T):
    x = (omega - V) / (2 * kB * T)
    
    # avoid overflow in cosh
    x = np.clip(x, -50, 50)
    
    return -1.0 / (4 * kB * T) * (1 / np.cosh(x)**2)

def thermal_integral(omega, g, V, T):
    """
    omega : 1D array (must be evenly spaced)
    g     : 1D array (same size as omega)
    V     : bias
    T     : temperature
    
    Returns:
        scalar integral
    """
    kernel = fermi_derivative_array(omega, V, T)
    
    # numerical integration (trapezoidal)
    return np.trapz(g * kernel, omega)

def dGdV_impurity(x, T, Delta, A, B1, C, beta, E0):
    return np.gradient(G_impurity_acc(x, T, Delta, A, B1, C, beta, E0), dV)

def dGdV_impurity_AppShen(x, Delta, a2, a3, S, M, M2):
    omega = np.linspace(-0.5, 0.5, len(x))  # energy grid for integration
    return np.gradient(thermal_integral(omega, G_impurity_AppShen(x, Delta, a2, a3, S, M, M2), x, T=10), dV)

def Gmagnon_full(V, C, Ec, Em, T=10):
    eV = np.abs(V)
    # term1 = safe_term1(Ec, k, T)
    term2 = (eV + Ec) / (np.exp((eV + Ec)/(kB*T)) - 1)
    term3 = (eV - Ec) / (1 - np.exp(-(eV - Ec)/(kB*T)))
    term2m = (eV + Em) / (np.exp((eV + Em)/(kB*T)) - 1)
    term3m = (eV - Em) / (1 - np.exp(-(eV - Em)/(kB*T)))
    
    # Handle NaN when eV ≈ Ec
    term3 = np.nan_to_num(term3, nan=0.0)
    term3m = np.nan_to_num(term3m, nan=0.0)
    
    return C * (term2 + term3 - term2m - term3m)

def magnondGdV_full(x, C=7.79e-1, Ec=3.2e-3, Em=100e-3):
    """
    Derivative of magnon conductance (IETS signal)
    Using finite difference to account for experimental conditions
    """
    V = x
    return np.gradient(Gmagnon_full(V, C, Ec, Em), dV)

# ---- 2D EEI correction ----
def G_eei_2D(x, T, lam):
    # energy = np.sqrt((e*x)**2 + (kB*T)**2)
    return -lam * np.log(np.abs(e*x/(kB*T)))

def dGdV_eei_2D(x, T, lam):
    return np.gradient(G_eei_2D(x, T, lam), dV)

# ---- combined model ----
def conductance(x, T, Delta, A, B1, C, beta,
                lam, E0):
    
    G_imp = G_impurity_acc(x, T, Delta, A, B1, C, beta, E0)
    
    delta = G_eei_2D(x, T, lam)
    
    return G_imp * (1 + delta)

def dGdV(x, T, Delta, A, B1, C, beta,
        lam, E0):
    
    G_imp = G_impurity_acc(x, T, Delta, A, B1, C, beta, E0)
    
    delta = G_eei_2D(x, T, lam)
    
    return np.gradient(G_imp * (1 + delta), dV)

param_ranges = {
    "T": (0, 15),
    "Delta": (0, 100e-3),
    "A": (1e-6, 1e-2),
    "B1": (-1e-2, -1e-6),
    "C": (1e-6, 1e-2),
    "beta": (1e-6, 1e-2),
    "E0": (0, 200e-3),
    "lam": (-1, 1),
    "a2": (1e-6, 1e-2),
    "a3": (1e-6, 1e-2)
}

dGdV.param_ranges = param_ranges
conductance.param_ranges = param_ranges
G_impurity.param_ranges = param_ranges
G_eei_2D.param_ranges = param_ranges
dGdV_eei_2D.param_ranges = param_ranges
dGdV_impurity.param_ranges = param_ranges
