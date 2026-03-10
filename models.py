import numpy as np

def gaussian(x, A=1e-3, mu=0, sigma=1):
    return A*np.exp(-(x-mu)**2/(2*sigma**2))

gaussian.param_ranges = {
    "A": (1e-10,1e2),
    "mu": (-10,10),
    "sigma": (1e-3,10)
}


def lorentzian(x, A=1, x0=0, gamma=1):
    return A/(1 + ((x-x0)/gamma)**2)

lorentzian.param_ranges = {
    "A": (1e-6,1e6),
    "x0": (-10,10),
    "gamma": (1e-3,10)
}