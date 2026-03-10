import numpy as np
import json

from lmfit import Parameters

def build_lmfit_params(instances):

    params = Parameters()

    for i, inst in enumerate(instances):

        for pname, val in inst["params"].items():

            pmin, pmax = inst["ranges"][pname]

            params.add(
                f"{pname}_{i}",
                value=val,
                min=pmin,
                max=pmax
            )

    return params

def evaluate_total_model_lmfit(x, params, instances):

    total = np.zeros_like(x)

    for i, inst in enumerate(instances):

        func = inst["func"]

        pvals = {
            p: params[f"{p}_{i}"].value
            for p in inst["params"]
        }

        xs = x - inst["shift"]

        try:
            y = func(xs, **pvals)
        except:
            y = np.zeros_like(x)

        # sanitize
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

        total += y

    return total

def residual_lmfit(params, x, data, instances):

    model = evaluate_total_model_lmfit(x, params, instances)

    res = model - data

    return np.nan_to_num(res, nan=1e10, posinf=1e10, neginf=-1e10) 