"""
⚛️ Quantum Product Search — Grover's Algorithm on IBM Quantum Hardware
======================================================================
Streamlit app that runs Grover's search on REAL IBM quantum computers.
Falls back to Aer simulator if IBM job is still in queue.

Run locally:
    streamlit run app.py
"""

import time
import math
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Qiskit core ───────────────────────────────────────────────────────────────
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import GroverOperator
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

# ── IBM Runtime ───────────────────────────────────────────────────────────────
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as IBMSampler

# ── Aer fallback ──────────────────────────────────────────────────────────────
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler

# ═════════════════════════════════════════════════════════════════════════════
# 1.  FAKE PRODUCT CATALOG  (16 products → 4 qubits, indices 0–15)
# ═════════════════════════════════════════════════════════════════════════════
PRODUCTS = [
    {"id":  0, "name": "SoundBuds Air",      "price": 1499, "rating": 4.2, "category": "earbuds",    "color": "white"},
    {"id":  1, "name": "BassBlast Pro",       "price": 2999, "rating": 4.5, "category": "headphones", "color": "black"},
    {"id":  2, "name": "QuietZone X",         "price": 1999, "rating": 3.8, "category": "headphones", "color": "white"},
    {"id":  3, "name": "RedBud Lite",         "price": 799,  "rating": 4.6, "category": "earbuds",    "color": "red"},
    {"id":  4, "name": "CrimsonTwist",        "price": 1299, "rating": 4.1, "category": "earbuds",    "color": "red"},
    {"id":  5, "name": "SportBeat 200",       "price": 1799, "rating": 3.5, "category": "earbuds",    "color": "blue"},
    {"id":  6, "name": "NeckArc Plus",        "price": 2500, "rating": 4.3, "category": "neckband",   "color": "black"},
    {"id":  7, "name": "RedMax Studio",       "price": 3500, "rating": 4.7, "category": "headphones", "color": "red"},
    {"id":  8, "name": "MicroBeat Nano",      "price": 599,  "rating": 3.2, "category": "earbuds",    "color": "white"},
    {"id":  9, "name": "AirVibe 40",          "price": 1899, "rating": 4.4, "category": "earbuds",    "color": "red"},
    {"id": 10, "name": "StereoStar Classic",  "price": 4999, "rating": 4.8, "category": "headphones", "color": "silver"},
    {"id": 11, "name": "ClearTone GX",        "price": 999,  "rating": 4.0, "category": "earbuds",    "color": "blue"},
    {"id": 12, "name": "RedFit Active",       "price": 1599, "rating": 4.5, "category": "earbuds",    "color": "red"},
    {"id": 13, "name": "DeepBass 360",        "price": 3200, "rating": 4.6, "category": "headphones", "color": "black"},
    {"id": 14, "name": "TwigBud Swift",       "price": 699,  "rating": 3.9, "category": "earbuds",    "color": "green"},
    {"id": 15, "name": "RubySound Elite",     "price": 1799, "rating": 4.3, "category": "earbuds",    "color": "red"},
]

N_PRODUCTS = len(PRODUCTS)   # 16
N_QUBITS   = int(math.log2(N_PRODUCTS))  # 4

# ═════════════════════════════════════════════════════════════════════════════
# 2.  IBM TOKEN LOADER  (Streamlit secrets → env var → manual input)
# ═════════════════════════════════════════════════════════════════════════════

def get_ibm_token() -> str | None:
    """Try Streamlit secrets first, then environment variable."""
    import os
    # 1. Streamlit Cloud secrets (set via app settings dashboard)
    try:
        return st.secrets["IBM_TOKEN"]
    except Exception:
        pass
    # 2. Local .env or system env var
    token = os.environ.get("IBM_TOKEN", "")
    return token if token else None


# ═════════════════════════════════════════════════════════════════════════════
# 3.  CLASSICAL SEARCH  (brute-force O(N) baseline)
# ═════════════════════════════════════════════════════════════════════════════

def classical_search(max_price: int, min_rating: float,
                     category: str, color: str) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    results = [
        p for p in PRODUCTS
        if p["price"]  <= max_price
        and p["rating"] >= min_rating
        and (category == "any" or p["category"] == category)
        and (color    == "any" or p["color"]    == color)
    ]
    return results, time.perf_counter() - t0


# ═════════════════════════════════════════════════════════════════════════════
# 4.  GROVER ORACLE  —  phase-flip every matching index
# ═════════════════════════════════════════════════════════════════════════════

def build_oracle(matching_indices: list[int], n_qubits: int) -> QuantumCircuit:
    """
    Phase oracle: marks each |i⟩ in matching_indices with −1 phase.
    Uses X-gates to set up target bitstring, then MCZ (H·MCX·H), then uncompute.
    """
    qc = QuantumCircuit(n_qubits, name="Oracle")
    for idx in matching_indices:
        bits = format(idx, f'0{n_qubits}b')[::-1]   # LSB-first
        # Flip qubits where bit == '0' → target becomes |111…1⟩
        for q, b in enumerate(bits):
            if b == '0':
                qc.x(q)
        # Multi-controlled Z via H·MCX·H on last qubit
        qc.h(n_qubits - 1)
        qc.mcx(list(range(n_qubits - 1)), n_qubits - 1)
        qc.h(n_qubits - 1)
        # Uncompute X flips
        for q, b in enumerate(bits):
            if b == '0':
                qc.x(q)
        qc.barrier()
    return qc


def optimal_iterations(n_marked: int, n_total: int) -> int:
    """Standard Grover optimal iteration: ⌊π / (4·arcsin(√(M/N)))⌋"""
    if n_marked == 0 or n_marked >= n_total:
        return 1
    theta = math.asin(math.sqrt(n_marked / n_total))
    return max(1, round(math.pi / (4 * theta)))


def build_grover_circuit(matching_indices: list[int]) -> tuple[QuantumCircuit, int]:
    """Builds full Grover circuit: H-layer + k × GroverOperator + measure.
    The circuit is decomposed to primitive gates so Aer can execute it directly.
    """
    n_iter = optimal_iterations(len(matching_indices), N_PRODUCTS)
    oracle = build_oracle(matching_indices, N_QUBITS)
    grover_op = GroverOperator(oracle, reflection_qubits=list(range(N_QUBITS)))

    qr = QuantumRegister(N_QUBITS, 'q')
    cr = ClassicalRegister(N_QUBITS, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(qr)
    for _ in range(n_iter):
        qc.compose(grover_op, inplace=True)
    qc.measure(qr, cr)

    # Decompose named sub-circuits (e.g. "Q", "Oracle", "Grover Diffuser")
    # into primitive gates so AerSimulator can execute without errors.
    decomposed = qc.decompose().decompose()
    return decomposed, n_iter


# ═════════════════════════════════════════════════════════════════════════════
# 5.  BACKEND RUNNERS
# ═════════════════════════════════════════════════════════════════════════════

def run_on_ibm(qc: QuantumCircuit, token: str,
               shots: int = 1024) -> tuple[dict, float, str, str]:
    """
    Submits circuit to least-busy real IBM quantum backend.
    Returns (counts, elapsed_sec, backend_name, job_id).
    Raises RuntimeError on failure.
    """
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform",
        token=token
    )
    backend = service.least_busy(
        simulator=False,
        operational=True,
        min_num_qubits=N_QUBITS
    )
    backend_name = backend.name

    # Transpile to native gate set of chosen backend
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    transpiled = pm.run(qc)

    sampler = IBMSampler(backend)
    t0 = time.perf_counter()
    job = sampler.run([transpiled], shots=shots)

    # Store job_id in session so user can poll later
    st.session_state["ibm_job_id"]      = job.job_id()
    st.session_state["ibm_token"]       = token
    st.session_state["ibm_backend"]     = backend_name

    st.info(f"📡 Job submitted to **{backend_name}** — Job ID: `{job.job_id()}`\n\n"
            f"Waiting for result (queue may take several minutes)…")

    result  = job.result()
    elapsed = time.perf_counter() - t0

    pub_result = result[0]
    counts_raw = pub_result.data.c.get_counts()
    counts = {int(k, 2): v for k, v in counts_raw.items()}
    return counts, elapsed, backend_name, job.job_id()


def run_on_aer(qc: QuantumCircuit,
               shots: int = 2048) -> tuple[dict, float]:
    """Runs circuit on local Aer CPU simulator. Returns (counts, elapsed_sec)."""
    sampler = AerSampler()
    t0 = time.perf_counter()
    job = sampler.run([qc], shots=shots)
    result = job.result()
    elapsed = time.perf_counter() - t0
    pub_result = result[0]
    counts_raw = pub_result.data.c.get_counts()
    counts = {int(k, 2): v for k, v in counts_raw.items()}
    return counts, elapsed


def poll_ibm_job(job_id: str, token: str) -> dict | None:
    """
    Poll a previously submitted IBM job by ID.
    Returns counts dict if DONE, None if still running.
    """
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    job = service.job(job_id)
    if job.status().name == "DONE":
        result = job.result()
        counts_raw = result[0].data.c.get_counts()
        return {int(k, 2): v for k, v in counts_raw.items()}
    return None


# ═════════════════════════════════════════════════════════════════════════════
# 6.  PLOTTING
# ═════════════════════════════════════════════════════════════════════════════

def plot_histogram(counts: dict, matching_indices: list[int],
                   shots: int, backend_name: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 4))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')

    all_idx = list(range(N_PRODUCTS))
    probs   = [counts.get(i, 0) / shots for i in all_idx]
    colors  = ['#00c8a0' if i in matching_indices else '#3a3f5c' for i in all_idx]

    ax.bar(all_idx, probs, color=colors, edgecolor='none', width=0.7)
    ax.set_xlabel("Product Index", color='white', fontsize=11)
    ax.set_ylabel("Probability",   color='white', fontsize=11)
    ax.set_title(f"Grover Measurement Probabilities  |  Backend: {backend_name}",
                 color='white', fontsize=12, pad=10)
    ax.tick_params(colors='white')
    ax.set_xticks(all_idx)
    ax.set_xticklabels([str(i) for i in all_idx], fontsize=8, color='white')
    ax.spines[:].set_color('#3a3f5c')

    uniform = 1 / N_PRODUCTS
    ax.axhline(uniform, color='#ff6b6b', linestyle='--', linewidth=1.2)

    teal = mpatches.Patch(color='#00c8a0', label='Matching products')
    gray = mpatches.Patch(color='#3a3f5c', label='Non-matching')
    line = plt.Line2D([0],[0], color='#ff6b6b', linestyle='--',
                      label=f'Uniform baseline ({uniform:.3f})')
    ax.legend(handles=[teal, gray, line],
              facecolor='#1c2130', labelcolor='white', fontsize=9)
    plt.tight_layout()
    return fig


def plot_speedup(c_time: float, q_time: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')
    methods = ['Classical\n(brute force)', 'Quantum\n(Grover)']
    times   = [c_time * 1000, q_time * 1000]
    ax.bar(methods, times, color=['#ff6b6b','#00c8a0'], width=0.4, edgecolor='none')
    ax.set_ylabel("Time (ms)", color='white')
    ax.set_title("Wall-Clock Comparison", color='white')
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#3a3f5c')
    for i, v in enumerate(times):
        ax.text(i, v + max(times)*0.02, f"{v:.2f} ms",
                ha='center', va='bottom', color='white', fontsize=9)
    plt.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# 7.  DISPLAY RESULTS  (shared between IBM + Aer paths)
# ═════════════════════════════════════════════════════════════════════════════

def display_results(counts: dict, matching_ids: list[int],
                    shots: int, q_time: float, c_time: float,
                    n_iter: int, backend_name: str, qc: QuantumCircuit):

    st.subheader("⚛️ Grover's Algorithm Results")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Backend",           backend_name)
    m2.metric("Grover Iterations", n_iter)
    m3.metric("Quantum Time",      f"{q_time:.1f}s")
    m4.metric("Marked States",     len(matching_ids))

    st.subheader("📊 Measurement Probability Histogram")
    fig_hist = plot_histogram(counts, matching_ids, shots, backend_name)
    st.pyplot(fig_hist)

    # Top 4 measured products
    sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    st.subheader("🏆 Top Measured Products")
    top_cols = st.columns(min(4, len(sorted_counts)))
    for col, (idx, cnt) in zip(top_cols, sorted_counts[:4]):
        prob = cnt / shots
        p    = PRODUCTS[idx]
        icon = "✅" if idx in matching_ids else "❌"
        col.markdown(f"""
        <div style='background:#1c2130;border-radius:10px;padding:12px;text-align:center;'>
          <div style='font-size:22px;'>{icon}</div>
          <b style='color:#00c8a0;'>#{idx} {p['name']}</b><br>
          <span style='color:#aaa;font-size:12px;'>₹{p['price']} · ⭐{p['rating']}</span><br>
          <span style='color:white;font-size:14px;'>Prob: <b>{prob:.3f}</b></span>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("⚡ Classical vs Quantum Wall-Clock Time")
    fig_spd = plot_speedup(c_time, q_time)
    st.pyplot(fig_spd)

    theoretical = math.sqrt(N_PRODUCTS / max(len(matching_ids), 1))
    st.info(f"""
    **Theoretical query-complexity speedup**: Grover uses ~O(√N/M) oracle calls  
    vs O(N) classical scan → **{theoretical:.1f}× fewer oracle queries** for this search.  
    *(On real hardware, noise reduces the amplitude spike — this is expected and normal.)*
    """)

    with st.expander("🔬 View Grover Circuit"):
        st.code(qc.draw(output='text', fold=80).__str__(), language='text')


# ═════════════════════════════════════════════════════════════════════════════
# 8.  STREAMLIT UI
# ═════════════════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="Quantum Product Search",
        page_icon="⚛️",
        layout="wide"
    )

    st.markdown("""
    <h1 style='text-align:center;color:#00c8a0;'>⚛️ Quantum Product Search</h1>
    <p style='text-align:center;color:#aaa;font-size:16px;'>
        Grover's Algorithm · IBM Quantum Real Hardware · 4 qubits · 16 products
    </p>
    <hr style='border:1px solid #3a3f5c;'>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    st.sidebar.header("🔍 Search Criteria")
    max_price  = st.sidebar.slider("Max Price (₹)", 500, 5000, 2000, step=100)
    min_rating = st.sidebar.slider("Min Rating ⭐", 1.0, 5.0, 4.0, step=0.1)
    categories = ["any"] + sorted({p["category"] for p in PRODUCTS})
    colors     = ["any"] + sorted({p["color"]    for p in PRODUCTS})
    category   = st.sidebar.selectbox("Category", categories)
    color      = st.sidebar.selectbox("Color",     colors)
    shots      = st.sidebar.select_slider("Shots",
                    options=[512, 1024, 2048], value=1024)

    st.sidebar.markdown("---")
    st.sidebar.header("⚛️ Quantum Backend")

    # IBM Token input
    token_from_secrets = get_ibm_token()
    if token_from_secrets:
        st.sidebar.success("✅ IBM Token loaded from secrets")
        ibm_token = token_from_secrets
    else:
        ibm_token = st.sidebar.text_input(
            "IBM Quantum API Token",
            type="password",
            help="Get it free at https://quantum.ibm.com → Profile → API Token"
        )
        if ibm_token:
            st.sidebar.success("✅ Token entered")
        else:
            st.sidebar.warning("⚠️ No token — will use Aer simulator")

    backend_choice = st.sidebar.radio(
        "Run on:",
        ["🖥️ IBM Real Quantum Hardware", "💻 Aer Simulator (instant, local)"],
        index=0 if ibm_token else 1
    )
    use_ibm = ("IBM" in backend_choice) and bool(ibm_token)

    st.sidebar.markdown("---")
    run_btn = st.sidebar.button("🚀 Run Quantum Search", use_container_width=True)

    # ── Catalog + Classical baseline ─────────────────────────────────────────
    col_cat, col_classic = st.columns([1, 2])

    with col_cat:
        st.subheader("📦 Full Catalog (16 products)")
        import pandas as pd
        df = pd.DataFrame(PRODUCTS)[["id","name","price","rating","category","color"]]
        st.dataframe(df, use_container_width=True, height=500)

    with col_classic:
        st.subheader("🧮 Classical Brute-Force Baseline")
        c_results, c_time = classical_search(max_price, min_rating, category, color)
        matching_ids = [p["id"] for p in c_results]

        if c_results:
            st.success(f"Found **{len(c_results)}** match(es) in **{c_time*1e6:.1f} µs**")
            for p in c_results:
                st.markdown(f"""
                <div style='background:#1c2130;border-radius:8px;padding:10px;margin:4px 0;'>
                  <b style='color:#00c8a0;'>#{p['id']} — {p['name']}</b><br>
                  ₹{p['price']} &nbsp;|&nbsp; ⭐{p['rating']} &nbsp;|&nbsp;
                  {p['category']} &nbsp;|&nbsp; {p['color']}
                </div>""", unsafe_allow_html=True)
        else:
            st.warning("No products match — try relaxing filters.")

    st.markdown("---")

    # ── IBM Job Poller (persistent across reruns) ─────────────────────────────
    if "ibm_job_id" in st.session_state and "ibm_results" not in st.session_state:
        st.info(f"📡 Pending IBM job: `{st.session_state['ibm_job_id']}`")
        if st.button("🔄 Check IBM Job Status"):
            with st.spinner("Checking job…"):
                try:
                    counts = poll_ibm_job(
                        st.session_state["ibm_job_id"],
                        st.session_state["ibm_token"]
                    )
                    if counts:
                        st.session_state["ibm_results"] = counts
                        st.success("✅ Job complete!")
                        st.rerun()
                    else:
                        st.warning("Still running — check back in a few minutes.")
                except Exception as e:
                    st.error(f"Poll error: {e}")

    # Show cached IBM results if available
    if "ibm_results" in st.session_state and "ibm_circuit" in st.session_state:
        st.success("✅ Showing results from IBM Quantum hardware job")
        display_results(
            counts       = st.session_state["ibm_results"],
            matching_ids = st.session_state.get("matching_ids", matching_ids),
            shots        = st.session_state.get("ibm_shots", shots),
            q_time       = st.session_state.get("ibm_q_time", 0),
            c_time       = c_time,
            n_iter       = st.session_state.get("ibm_n_iter", 1),
            backend_name = st.session_state.get("ibm_backend", "IBM Quantum"),
            qc           = st.session_state["ibm_circuit"]
        )

    # ── Main run button ───────────────────────────────────────────────────────
    if run_btn:
        if not matching_ids:
            st.error("❌ No matching products — Grover has nothing to amplify. Relax your filters.")
            return

        qc, n_iter = build_grover_circuit(matching_ids)

        # ── IBM path ──────────────────────────────────────────────────────────
        if use_ibm:
            st.markdown("### ⚛️ Running on IBM Quantum Real Hardware")
            st.warning("""
            **Important**: IBM free tier jobs enter a shared queue.  
            Wait time is typically **5–60 minutes** depending on system load.  
            The app will show a Job ID — use the **Check Job Status** button to retrieve results.
            """)
            try:
                with st.spinner("Connecting to IBM Quantum and submitting job…"):
                    counts, q_time, backend_name, job_id = run_on_ibm(
                        qc, ibm_token, shots=shots
                    )
                # If we get here, job completed synchronously
                st.session_state["ibm_results"]  = counts
                st.session_state["ibm_circuit"]  = qc
                st.session_state["ibm_shots"]    = shots
                st.session_state["ibm_q_time"]   = q_time
                st.session_state["ibm_n_iter"]   = n_iter
                st.session_state["matching_ids"] = matching_ids
                display_results(counts, matching_ids, shots, q_time,
                                c_time, n_iter, backend_name, qc)

            except Exception as e:
                st.error(f"IBM Quantum error: {e}")
                st.info("Falling back to Aer simulator for preview…")
                counts, q_time = run_on_aer(qc, shots=shots)
                display_results(counts, matching_ids, shots, q_time,
                                c_time, n_iter, "Aer Simulator (fallback)", qc)

        # ── Aer path ──────────────────────────────────────────────────────────
        else:
            with st.spinner("Running on Aer Simulator…"):
                counts, q_time = run_on_aer(qc, shots=shots)
            display_results(counts, matching_ids, shots, q_time,
                            c_time, n_iter, "AerSimulator (local)", qc)

    else:
        if not run_btn and "ibm_results" not in st.session_state:
            st.info("""
            👈 Set filters in the sidebar and click **Run Quantum Search**.

            ### How it works
            1. Filters select **M matching products** out of N=16.
            2. A **phase oracle** marks each matching index with a −1 phase flip using MCZ gates.
            3. **Grover's diffuser** amplifies marked amplitudes over ⌊π√(N/M)/4⌋ iterations.
            4. Real IBM quantum hardware measures — matching products have the highest probability.

            > 🧪 **Best demo query**: price ≤ 2000 · rating ≥ 4.0 · earbuds · red  
            > Expected matches: #4, #9, #12, #15
            """)


if __name__ == "__main__":
    main()