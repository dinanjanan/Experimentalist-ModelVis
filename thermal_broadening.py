import numpy as np
from scipy.signal import fftconvolve

kB = k = 8.617333262e-5  # eV/K
T = 10

def safe_term1(Ec, k, T, eps=1e-300):
    T = np.maximum(T, eps)
    x = Ec / (k * T)

    # When x is large, exp(-x) is ~0, so log(1 - exp(-x)) ≈ 0
    small = x > 50  # threshold where exp(-x) is negligible

    result = np.zeros_like(x)
    result[~small] = -2 * k * T * np.log1p(-np.exp(-x[~small]))
    
    return result

def Gmagnon(V, C, Ec, T=10):
    """
    Magnon contribution to conductance (Eq. 12)
    """
    eV = np.abs(V)
    term1 = safe_term1(Ec, k, T)
    term2 = (eV + Ec) / (np.exp((eV + Ec)/(k*T)) - 1)
    term3 = (eV - Ec) / (1 - np.exp(-(eV - Ec)/(k*T)))
    
    # Handle NaN when eV ≈ Ec
    term3 = np.nan_to_num(term3, nan=0.0)
    
    return C * (term1 + term2 + term3)

def Ffunction(E, E0, T=10):
    """
    F function for impurity scattering (Eq. 17 approximation)
    """
    numerator = np.log(1 + E0/(k*T + E))
    denominator = 1 - (k*T)/(E0 + 0.4*E) + 12*(k*T)**2/(E0 + 2.4*E)**2
    return numerator / denominator

def Gimpurity(V, G3, E0, Delta=0, T=10):
    """
    Impurity contribution to conductance (Eq. 20)
    """
    eV = np.abs(V)
    F0 = Ffunction(eV, E0, T)
    Fplus = Ffunction(np.abs(V + Delta), E0, T)
    Fminus = Ffunction(np.abs(V - Delta), E0, T)

    return -G3 * (F0 + 0.5*Fplus + 0.5*Fminus)

def magnondGdV(V, C, Ec, dV):
    """
    Derivative of magnon conductance (IETS signal)
    Using finite difference to account for experimental conditions
    """
    Gplus = Gmagnon(V + dV, C, Ec)
    Gminus = Gmagnon(V - dV, C, Ec)

    return (Gplus - Gminus) / (2 * dV)

def impuritydGdV(V, G3, E0, Delta, dV):
    """
    Derivative of impurity conductance (IETS signal)
    Using finite difference to account for experimental conditions
    """
    Gplus = Gimpurity(V + dV, G3, E0, Delta)
    Gminus = Gimpurity(V - dV, G3, E0, Delta)

    return (Gplus - Gminus) / (2 * dV)

def intrinsic_spectrum(eV, Vrms, C, Ec, G3, E0, Delta):
    return magnondGdV(eV, C, Ec, Vrms) + impuritydGdV(eV, G3, E0, Delta, Vrms)

def thermal_kernel(E, T):

    x = E / (kB * T)

    chi = np.zeros_like(x, dtype=float)

    small = np.abs(x) < 1e-4

    # exact limiting value at x -> 0
    chi[small] = 1.0 / (6.0 * kB * T)

    xs = x[~small]

    sinh_half = np.sinh(xs / 2.0)
    coth_half = np.cosh(xs / 2.0) / sinh_half

    chi[~small] = (
        (xs * coth_half - 2.0)
        / (4.0 * kB * T * sinh_half**2)
    )

    return chi

def lockin_kernel(E, Vrms):

    Vm = np.sqrt(2) * Vrms  # peak modulation

    phi = np.zeros_like(E)

    mask = np.abs(E) < Vm

    phi[mask] = (
        8.0
        / (3.0 * np.pi * Vm**4)
        * (Vm**2 - E[mask]**2)**1.5
    )

    return phi

def iets_model(x, C, Ec, G3, E0, Delta, T, Vrms):
    E = x

    dE = E[1] - E[0]

    # intrinsic excitation spectrum
    D = intrinsic_spectrum(E, Vrms, C, Ec, G3, E0, Delta)
    # return D

    # thermal broadening
    chi = thermal_kernel(E, T)
    therm = fftconvolve(D, chi, mode='same') * dE
    return therm
    # lock-in broadening
    phi = lockin_kernel(E, Vrms)
    final = fftconvolve(therm, phi, mode='same') * dE

    return final

param_ranges = {
    "T": (0, 15),
    "Delta": (0, 100e-3),
    "G3": (1e-6, 1e-2),
    "A": (1e-6, 1e-2),
    "B1": (-1e-2, -1e-6),
    "C": (1e-6, 1e-2),
    "Ec": (1e-3, 10e-3),
    "beta": (1e-6, 1e-2),
    "E0": (0, 200e-3),
    "lam": (-1, 1),
    "a2": (1e-6, 1e-2),
    "a3": (1e-6, 1e-2),
    "Vrms": (1e-6, 6e-3)
}

iets_model.param_ranges = param_ranges
