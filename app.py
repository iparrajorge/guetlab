import streamlit as st
import pandas as pd
from skopt import Optimizer
from skopt.space import Real, Integer
import numpy as np
import matplotlib.pyplot as plt

# --- Page Configuration ---
st.set_page_config(page_title="Guetlab Minimalist", layout="wide")

# --- Session State Management ---
if 'var_ids' not in st.session_state:
    st.session_state.var_ids = [0]
if 'var_id_counter' not in st.session_state:
    st.session_state.var_id_counter = 1
if 'experiments' not in st.session_state:
    st.session_state.experiments = []
if 'current_suggestion' not in st.session_state:
    st.session_state.current_suggestion = None
if 'n_parallel_last' not in st.session_state:
    st.session_state.n_parallel_last = 1

st.title("🧪 Guetlab")
st.markdown("Optimization without the friction.")

# --- Section 1: Optimization Settings ---
st.header("1. Optimization Settings")
col_a, col_b, col_c, col_d = st.columns([1, 1, 1, 2])
with col_a:
    goal = st.radio("Goal", ["Maximize", "Minimize"], horizontal=True)
with col_b:
    n_parallel = st.number_input("Parallel points", min_value=1, max_value=10, value=1, step=1)
    if n_parallel != st.session_state.n_parallel_last:
        st.session_state.current_suggestion = None
        st.session_state.n_parallel_last = n_parallel
with col_c:
    obj_name = st.text_input("Objective name", value="result")
with col_d:
    if n_parallel > 1:
        st.caption("Constant Liar strategy — the GP will suggest multiple points at once using the mean of observed results as a placeholder.")
    else:
        st.caption(f"App will treat higher numbers as {'better' if goal == 'Maximize' else 'worse'}.")
st.divider()

# --- Section 2: Define Search Space ---
st.header("2. Define Search Space")
variables = []
var_names = []

to_remove = None
for i, vid in enumerate(st.session_state.var_ids):
    with st.container(border=True):
        cols = st.columns([3, 2, 2, 2, 0.3])
        v_name = cols[0].text_input("Variable Name", value=f"var_{vid+1}", key=f"n_{vid}")
        v_type = cols[1].selectbox("Type", ["Real", "Integer"], key=f"t_{vid}")
        v_min = cols[2].number_input("Min", value=0.0 if v_type == "Real" else 0, key=f"min_{vid}")
        v_max = cols[3].number_input("Max", value=1.0 if v_type == "Real" else 100, key=f"max_{vid}")
        if cols[4].button("✕", key=f"remove_{vid}", help="Remove this variable"):
            to_remove = vid

        var_names.append(v_name)
        if v_type == "Real":
            variables.append(Real(float(v_min), float(v_max), name=v_name))
        else:
            variables.append(Integer(int(v_min), int(v_max), name=v_name))

if to_remove is not None and len(st.session_state.var_ids) > 1:
    st.session_state.var_ids.remove(to_remove)
    st.session_state.current_suggestion = None
    st.rerun()

if st.button("➕ Add Variable"):
    st.session_state.var_ids.append(st.session_state.var_id_counter)
    st.session_state.var_id_counter += 1
    st.session_state.current_suggestion = None
    st.rerun()

st.divider()

# --- Section 2: Brain (Logic happens before UI rendering) ---
opt = Optimizer(variables, base_estimator="GP", acq_func="EI", n_initial_points=1, random_state=None)

# Feed history to the optimizer
if st.session_state.experiments:
    df_hist = pd.DataFrame(st.session_state.experiments, columns=var_names + [obj_name])
    X_data = df_hist[var_names].values.tolist()
    y_data = df_hist[obj_name].values.tolist()
    if goal == "Maximize":
        y_data = [-y for y in y_data]
    opt.tell(X_data, y_data)

# Generate a suggestion if we don't have one cached
if st.session_state.current_suggestion is None:
    if n_parallel == 1:
        st.session_state.current_suggestion = [opt.ask()]
    else:
        st.session_state.current_suggestion = opt.ask(n_points=n_parallel, strategy="cl_mean")

# --- Section 3: Next Experiment & Recording (Combined) ---
st.header("3. Active Experiment")
n_suggestions = len(st.session_state.current_suggestion)

if n_suggestions > 1:
    st.info(f"The {n_suggestions} points below are suggested by the Constant Liar algorithm. Run them in parallel, enter all results, then save.")
else:
    st.info("The values below are suggested by the AI. Run the experiment, type the result, and save.")

iteration = len(st.session_state.experiments)
new_data_points = []
res_vals = []

for pt_idx, suggestion in enumerate(st.session_state.current_suggestion):
    with st.container(border=True):
        if n_suggestions > 1:
            st.caption(f"Point {pt_idx + 1}")
        cols = st.columns(len(variables) + 1)
        new_data_point = []

        for i, var in enumerate(variables):
            suggested_val = suggestion[i]
            if isinstance(var, Real):
                val = cols[i].number_input(
                    f"{var.name}",
                    value=float(suggested_val),
                    format="%.4f",
                    key=f"input_{pt_idx}_{i}_{iteration}"
                )
            else:
                val = cols[i].number_input(
                    f"{var.name}",
                    value=int(suggested_val),
                    key=f"input_{pt_idx}_{i}_{iteration}"
                )
            new_data_point.append(val)

        res_val = cols[-1].number_input(
            "Result (Outcome)",
            value=None,
            placeholder="Enter result...",
            key=f"res_input_{pt_idx}_{iteration}"
        )
        skip = st.checkbox(
            "⚠️ Experiment failed — skip this point",
            value=False,
            key=f"skip_{pt_idx}_{iteration}"
        )
        new_data_points.append(new_data_point)
        res_vals.append((res_val, skip))

if st.button("✅ Save Results & Get Next Suggestion", type="primary", use_container_width=True):
    missing = [
        i + 1 for i, (res, skip) in enumerate(res_vals)
        if res is None and not skip
    ]
    if missing:
        st.warning(f"Please enter a result for point(s) {missing} or mark them as failed.")
    else:
        for pt, (res, skip) in zip(new_data_points, res_vals):
            if not skip:
                st.session_state.experiments.append(pt + [res])
        st.session_state.current_suggestion = None
        st.rerun()
        
# --- Section 4: History ---

with st.expander("📊 View History / Upload CSV", expanded=False):
    # --- CSV Upload ---
    uploaded_file = st.file_uploader("Upload a CSV to seed the optimizer", type=["csv"])
    if uploaded_file is not None:
        df_upload = pd.read_csv(uploaded_file)
        expected_cols = var_names + [obj_name]
        missing_cols = [c for c in expected_cols if c not in df_upload.columns]
        if missing_cols:
            st.error(f"CSV is missing these columns: {missing_cols}. Expected: {expected_cols}")
        else:
            st.dataframe(df_upload, use_container_width=True)
            st.caption(f"{len(df_upload)} rows found in CSV.")
            if st.session_state.experiments:
                col_merge, col_replace, col_cancel = st.columns(3)
                with col_merge:
                    if st.button("➕ Merge with existing data"):
                        new_rows = df_upload[expected_cols].values.tolist()
                        st.session_state.experiments.extend(new_rows)
                        st.session_state.current_suggestion = None
                        st.success(f"Merged {len(new_rows)} rows.")
                        st.rerun()
                with col_replace:
                    if st.button("🔄 Replace existing data"):
                        new_rows = df_upload[expected_cols].values.tolist()
                        st.session_state.experiments = new_rows
                        st.session_state.current_suggestion = None
                        st.success(f"Replaced with {len(new_rows)} rows.")
                        st.rerun()
                with col_cancel:
                    if st.button("✕ Cancel"):
                        st.rerun()
            else:
                if st.button("📥 Load CSV", type="primary"):
                    new_rows = df_upload[expected_cols].values.tolist()
                    st.session_state.experiments = new_rows
                    st.session_state.current_suggestion = None
                    st.success(f"Loaded {len(new_rows)} rows.")
                    st.rerun()

    st.divider()

    # --- History table ---
    if st.session_state.experiments:
        df_display = pd.DataFrame(st.session_state.experiments, columns=var_names + [obj_name])
        st.dataframe(df_display, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            if st.button("🗑️ Clear All Data"):
                st.session_state.experiments = []
                st.session_state.current_suggestion = None
                st.rerun()
        with c2:
            st.download_button("📥 Download CSV", df_display.to_csv(index=False), "results.csv")
    else:
        st.caption("No observations yet.")

# --- Section 5: Visualization ---
if len(st.session_state.experiments) >= 2:
    st.divider()
    st.header("4. GP Model View")

    df_viz = pd.DataFrame(st.session_state.experiments, columns=var_names + [obj_name])

    if len(var_names) == 1:
        # ── 1D: full GP curve with uncertainty band ───────────────────────
        vname = var_names[0]
        var = variables[0]
        x_lo, x_hi = float(var.low), float(var.high)

        x_grid = np.linspace(x_lo, x_hi, 300).reshape(-1, 1)
        gp_model = opt.models[-1]   # the GP skopt just fitted

        # skopt transforms inputs — use its space to transform the grid
        x_grid_t = opt.space.transform(x_grid.tolist())
        y_mean, y_std = gp_model.predict(x_grid_t, return_std=True)

        # Flip sign back if maximizing
        if goal == "Maximize":
            y_mean = -y_mean

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x_grid, y_mean, color="#e63946", linewidth=2, label="GP mean")
        ax.fill_between(
            x_grid.flatten(),
            y_mean - y_std,
            y_mean + y_std,
            alpha=0.2,
            color="#e63946",
            label="±1 std",
        )
        ax.scatter(
            df_viz[vname],
            df_viz[obj_name],
            color="#1d3557",
            zorder=5,
            s=60,
            label="Observations",
        )
        # Mark the next suggestion
        sug_x = st.session_state.current_suggestion[0][0]
        ax.axvline(sug_x, color="#457b9d", linestyle="--", linewidth=1.5,
                   label=f"Next suggestion: {sug_x:.4f}")

        ax.set_xlabel(vname)
        ax.set_ylabel(obj_name)
        ax.set_title("Gaussian Process surrogate model")
        ax.legend(fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)

    else:
        # ── Multi-variable: one partial dependence plot per variable ─────
        st.caption("Showing partial dependence — each plot varies one parameter while others are held at their observed best.")

        best_row = df_viz.loc[df_viz[obj_name].idxmax() if goal == "Maximize" else df_viz[obj_name].idxmin()]
        gp_model = opt.models[-1]
        n_cols = min(len(var_names), 3)
        cols = st.columns(n_cols)

        for idx, (vname, var) in enumerate(zip(var_names, variables)):
            x_lo = float(var.low) if isinstance(var, Real) else float(var.low)
            x_hi = float(var.high) if isinstance(var, Real) else float(var.high)
            x_grid = np.linspace(x_lo, x_hi, 100)

            y_means = []
            for xval in x_grid:
                point = [best_row[n] if n != vname else xval for n in var_names]
                point_t = opt.space.transform([point])
                y_pred = gp_model.predict(point_t)[0]
                y_means.append(-y_pred if goal == "Maximize" else y_pred)

            fig, ax = plt.subplots(figsize=(4, 3))
            ax.plot(x_grid, y_means, color="#e63946", linewidth=2)
            ax.scatter(df_viz[vname], df_viz[obj_name], color="#1d3557", s=40, zorder=5)
            ax.set_xlabel(vname)
            ax.set_ylabel(obj_name)
            ax.set_title(f"Partial dependence: {vname}")
            fig.tight_layout()
            cols[idx % n_cols].pyplot(fig)

    # ── Convergence chart (shown for all cases) ───────────────────────────
    st.divider()
    st.caption("Convergence — how the best result has improved over time.")

    results = df_viz[obj_name].tolist()
    if goal == "Maximize":
        running_best = [max(results[:i+1]) for i in range(len(results))]
    else:
        running_best = [min(results[:i+1]) for i in range(len(results))]

    # GP predicted value at next suggestion
    next_point = st.session_state.current_suggestion[0]
    next_point_t = opt.space.transform([next_point])
    gp_model = opt.models[-1]
    next_mean = gp_model.predict(next_point_t)[0]
    next_mean = -next_mean if goal == "Maximize" else next_mean

    x_obs = list(range(1, len(results) + 1))
    x_next = len(results) + 1

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(x_obs, results, color="#1d3557", zorder=5, s=60, label="Observations")
    ax.step(x_obs, running_best, color="#e63946", linewidth=2,
            where="post", label="Running best")
    ax.scatter(x_next, next_mean, color="#457b9d", zorder=5, s=80,
               marker="*", label="GP prediction for next point")
    ax.axvline(x_next, color="#457b9d", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xlabel("Experiment #")
    ax.set_ylabel(obj_name)
    ax.set_title("Convergence")
    ax.legend(fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)       