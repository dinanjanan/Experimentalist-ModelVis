import streamlit as st
import numpy as np
import pandas as pd
import inspect
import importlib.util
import plotly.graph_objects as go

from optimiser import build_lmfit_params, evaluate_total_model_lmfit, residual_lmfit
from lmfit import fit_report, minimize

st.set_page_config(layout="wide")

st.title("Experimentalist: Model Visualizer")

# ---------------------------------------------------
# Utilities
# ---------------------------------------------------

def load_module(uploaded_file):
    spec = importlib.util.spec_from_loader("user_models", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(uploaded_file.read().decode(), module.__dict__)
    return module

 
def find_functions(module):
    funcs = {}
    for name, obj in module.__dict__.items():
        if callable(obj):
            sig = inspect.signature(obj)
            if "x" in sig.parameters:
                funcs[name] = obj
    return funcs


def get_params(func):
    sig = inspect.signature(func)
    params = {}
    for name, p in sig.parameters.items():
        if name != "x":
            default = p.default if p.default != inspect._empty else 1.0
            params[name] = default
    return params


def get_ranges(func, params):
    ranges = {}
    meta = getattr(func, "param_ranges", {})
    for p in params:
        if p in meta:
            ranges[p] = meta[p]
        else:
            ranges[p] = (-10, 10)
    return ranges

def parameter_control(label, inst, p, i):

    # keys for session state
    val_key = f"{p}_val_{i}"
    min_key = f"{p}_min_{i}"
    max_key = f"{p}_max_{i}"

    # initialise state
    if val_key not in st.session_state:
        st.session_state[val_key] = inst["params"][p]

    if min_key not in st.session_state:
        st.session_state[min_key] = inst["ranges"][p][0]

    if max_key not in st.session_state:
        st.session_state[max_key] = inst["ranges"][p][1]

    step = (st.session_state[max_key] - st.session_state[min_key]) / 1000
    if step <= 0:
        step = abs(st.session_state[max_key]) * 1e-6 or 1e-12

    # layout
    col1, col2, col3 = st.columns([2,1,1])

    # slider
    val = col1.slider(
        label,
        min_value=float(st.session_state[min_key]),
        max_value=float(st.session_state[max_key]),
        value=float(st.session_state[val_key]),
        step=float(step),
        key=val_key,
        format="%.2e"
    )

    # editable bounds
    new_min = col2.number_input(
        "min",
        value=float(st.session_state[min_key]),
        key=min_key,
        format="%.2e"
    )

    new_max = col3.number_input(
        "max",
        value=float(st.session_state[max_key]),
        key=max_key,
        format="%.2e"
    )

    return val

def sci_slider(label, min_val, max_val, value, key):
    return st.slider(
        label,
        min_value=float(min_val),
        max_value=float(max_val),
        value=float(value),
        key=key,
        format="%.2e"
    )


# ---------------------------------------------------
# Sidebar
# ---------------------------------------------------

sidebar_tabs = st.sidebar.tabs(["Data & Models", "Function Instances"])

tab_main = sidebar_tabs[0]
tab_instances = sidebar_tabs[1]

if "instances" not in st.session_state:
    st.session_state.instances = []

if "fit_result" not in st.session_state:
    st.session_state.fit_result = None

with tab_main:

    st.header("Model Loader")

    uploaded_model = st.file_uploader("Upload model python file", type=["py"])

    functions = {}

    if uploaded_model:
        module = load_module(uploaded_model)
        functions = find_functions(module)

    dataset = st.file_uploader("Upload dataset (csv)", type=["csv"])

    df = None
    if dataset:
        df = pd.read_csv(dataset)

    st.header("X Domain")

    xmin = st.number_input("xmin", value=-10.0)
    xmax = st.number_input("xmax", value=10.0)
    points = st.number_input("points", value=500)

    x = np.linspace(xmin, xmax, int(points))

    st.header("Add Function")

    if functions:
        fname = st.selectbox("Function", list(functions.keys()))

        if st.button("Add instance"):
            func = functions[fname]

            st.session_state.instances.append({
                "name": fname,
                "func": func,
                "params": get_params(func),
                "ranges": get_ranges(func, get_params(func)),
                "visible": True,
                "shift": 0.0,
                "pos_params": False
            })



# ---------------------------------------------------
# Plotting
# ---------------------------------------------------

fig = go.Figure()

total = np.zeros_like(x)
remove_index = None

with tab_instances:

    st.header("Function Instances")

    for i, inst in enumerate(st.session_state.instances):

        func = inst["func"]

        with st.expander(f"{inst['name']} instance {i}", expanded=True):

            col1, col2, col3, col4 = st.columns([1,1,1,1])

            inst["visible"] = col1.checkbox(
                "Visible", value=inst["visible"], key=f"vis{i}"
            )

            inst["pos_params"] = col2.checkbox(
                "Separate +/- x params",
                value=inst["pos_params"],
                key=f"sep{i}"
            )

            inst["shift"] = col3.number_input(
                "Horizontal shift",
                value=inst["shift"],
                key=f"shift{i}",
                format="%.2e"
            )

            if col4.button("Remove", key=f"remove{i}"):
                remove_index = i

            params = {}

            for p in inst["params"]:
                val = parameter_control(p, inst, p, i)
                params[p] = val

            # SAVE PARAMETERS
            inst["params"] = {
                k: v if not isinstance(v, tuple) else v[0]
                for k, v in params.items()
            }

        # -----------------------------
        # COMPUTE SECTION (outside expander but inside loop)
        # -----------------------------

        xs = x - inst["shift"]

        try:

            if inst["pos_params"]:

                y = np.zeros_like(x)

                mask = xs >= 0

                p_pos = {k: v[0] for k, v in params.items()}
                p_neg = {k: v[1] for k, v in params.items()}

                y[mask] = func(xs[mask], **p_pos)
                y[~mask] = func(xs[~mask], **p_neg)

            else:

                y = func(xs, **params)

        except Exception as e:

            st.error(f"Error evaluating {inst['name']} instance {i}: {e}")
            y = np.zeros_like(x)

        # -----------------------------
        # ADD TO PLOT
        # -----------------------------

        if inst["visible"]:
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines",
                    name=f"{inst['name']} {i}"
                )
            )

        total += y

    if remove_index is not None:
        st.session_state.instances.pop(remove_index)
        st.rerun()

# ---------------------------------------------------
# Total model
# ---------------------------------------------------

fig.add_trace(go.Scatter(
    x=x,
    y=total,
    mode="lines",
    name="Total",
    line=dict(width=4)
))

fit_total = None

if st.session_state.fit_result is not None:

    fit_total = evaluate_total_model_lmfit(
        x,
        st.session_state.fit_result.params,
        st.session_state.instances
    )

if st.session_state.fit_result is not None:

    params = st.session_state.fit_result.params

    for i, inst in enumerate(st.session_state.instances):

        func = inst["func"]

        pvals = {
            p: params[f"{p}_{i}"].value
            for p in inst["params"]
        }

        xs = x - inst["shift"]

        y = func(xs, **pvals)

        print(f"Fitted params for {inst['name']} {i}: {pvals}")

        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=f"Fit {inst['name']} {i}",
                line=dict(dash="dot")
            )
        )
    
    fig.add_trace(
        go.Scatter(
            x=x,
            y=fit_total,
            mode="lines",
            name="Fit Total",
            line=dict(dash="dot", width=2)
        )
    )

# ---------------------------------------------------
# Dataset
# ---------------------------------------------------

if df is not None:

    cols = st.columns(2)

    xcol = cols[0].selectbox("Dataset X column", df.columns)
    ycol = cols[1].selectbox("Dataset Y column", df.columns)

    fig.add_trace(go.Scatter(
        x=df[xcol],
        y=df[ycol],
        mode="markers",
        name="Dataset"
    ))

fig.update_layout(
    height=700,
    template="plotly_dark"
)

st.plotly_chart(fig, use_container_width=True)

fit_result = None

if df is not None and len(st.session_state.instances) > 0:

    st.header("Fit")

    if st.button("Fit total model to dataset"):

        xdata = df[xcol].values
        ydata = df[ycol].values

        params = build_lmfit_params(st.session_state.instances)

        fit_result = minimize(
            residual_lmfit,
            params,
            args=(xdata, ydata, st.session_state.instances)
        )

        st.session_state.fit_result = fit_result

        st.rerun()

    if st.session_state.fit_result is not None:
        st.subheader("Fit Statistics")
        st.text(fit_report(st.session_state.fit_result))

        # # update sliders with fitted values
        # for name, par in fit_result.params.items():

        #     pname, idx = name.rsplit("_",1)
        #     idx = int(idx)

        #     st.session_state.instances[idx]["params"][pname] = par.value

