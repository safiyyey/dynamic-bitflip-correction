"""Run all 16 error/logical combinations, save CSV tables and histograms."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from qiskit_aer import AerSimulator

from src.circuit import build_bitflip_circuit

ERROR_CASES = [
    (),
    (0,),
    (1,),
    (2,),
    (0, 1),
    (0, 2),
    (1, 2),
    (0, 1, 2),
]

EXPECTED_SYNDROME_S0S1 = {
    (): "00",
    (0,): "10",
    (1,): "11",
    (2,): "01",
    (0, 1): "01",
    (0, 2): "11",
    (1, 2): "10",
    (0, 1, 2): "00",
}

RESULTS_PATH = Path("results/cases.csv")
FIGURES_DIR = Path("figures")


def _format_error_label(errors):
    return "+".join(f"d{q}" for q in errors) if errors else "none"


def _expected_final_state(logical, errors):
    # Single-qubit errors are corrected; 2 or 3 errors flip the logical state.
    if len(errors) <= 1:
        bit = str(logical)
    else:
        bit = str(1 - logical)
    return bit * 3


def _outcome_status(logical, errors, final_state):
    expected = _expected_final_state(logical, errors)
    if final_state != expected:
        return "mismatch"
    if len(errors) == 0:
        return "ok"
    if len(errors) == 1:
        return "corrected"
    if len(errors) == 2:
        return "wrong_correction"
    return "undetected"


def run_all_cases(shots=1000):
    """Execute 8 error cases x |0>, |1> = 16 runs, save CSV and histograms."""
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    sim = AerSimulator(seed_simulator=42)
    rows = []

    for logical in (0, 1):
        for errors in ERROR_CASES:
            qc = build_bitflip_circuit(errors=errors, logical=logical, noise_slot=False)
            counts = sim.run(qc, shots=shots).result().get_counts()

            # Qiskit count keys are formatted as "<out> <syn>" (MSB to LSB).
            syn_counts = {}
            out_counts = {}
            for key, n in counts.items():
                out_bits, syn_bits = key.split()
                syn_s0s1 = syn_bits[::-1]
                syn_counts[syn_s0s1] = syn_counts.get(syn_s0s1, 0) + n
                out_counts[out_bits] = out_counts.get(out_bits, 0) + n

            measured_syndrome = max(syn_counts.items(), key=lambda kv: kv[1])[0]
            measured_final = max(out_counts.items(), key=lambda kv: kv[1])[0]
            expected_syndrome = EXPECTED_SYNDROME_S0S1[errors]
            expected_final = _expected_final_state(logical, errors)

            expected_corrected = len(errors) <= 1
            corrected = all(key.split()[0] == expected_final for key in counts)
            status = _outcome_status(logical, errors, measured_final)

            err_label = _format_error_label(errors)
            rows.append({
                "logical": logical,
                "errors": err_label,
                "num_errors": len(errors),
                "expected_syndrome_s0s1": expected_syndrome,
                "measured_syndrome_s0s1": measured_syndrome,
                "expected_final_out": expected_final,
                "measured_final_out": measured_final,
                "expected_corrected": expected_corrected,
                "corrected": corrected,
                "status": status,
                "shots": shots,
            })

            # Save histogram of "<out> <syn>" counts for each of the 16 cases.
            labels = sorted(counts.keys())
            values = [counts[k] for k in labels]
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            ax.bar(labels, values, color="#1f77b4")
            ax.set_title(f"Logical |{logical}>, errors={err_label} (shots={shots})")
            ax.set_xlabel("Outcome (out syn)")
            ax.set_ylabel("Counts")
            ax.set_ylim(0, shots * 1.08)
            ax.grid(axis="y", alpha=0.3)
            plt.xticks(rotation=30, ha="right")

            fig_name = f"hist_L{logical}_{err_label.replace('+', '_')}.png"
            fig.savefig(FIGURES_DIR / fig_name, dpi=180, bbox_inches="tight")
            plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_PATH, index=False)
    return df
