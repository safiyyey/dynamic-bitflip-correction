"""Automated checks for all 16 bit-flip error/logical combinations."""

import pytest
from qiskit_aer import AerSimulator

from src.circuit import build_bitflip_circuit

CASES = [
    # (logical, errors, expected_s0s1, expected_out, should_match_logical)
    (0, (), "00", "000", True),
    (0, (0,), "10", "000", True),
    (0, (1,), "11", "000", True),
    (0, (2,), "01", "000", True),
    (0, (0, 1), "01", "111", False),
    (0, (0, 2), "11", "111", False),
    (0, (1, 2), "10", "111", False),
    (0, (0, 1, 2), "00", "111", False),
    (1, (), "00", "111", True),
    (1, (0,), "10", "111", True),
    (1, (1,), "11", "111", True),
    (1, (2,), "01", "111", True),
    (1, (0, 1), "01", "000", False),
    (1, (0, 2), "11", "000", False),
    (1, (1, 2), "10", "000", False),
    (1, (0, 1, 2), "00", "000", False),
]


@pytest.mark.parametrize(
    "logical,errors,expected_s0s1,expected_out,should_match_logical",
    CASES,
)
def test_all_16_error_cases(
    logical, errors, expected_s0s1, expected_out, should_match_logical
):
    sim = AerSimulator(seed_simulator=42)
    qc = build_bitflip_circuit(errors=errors, logical=logical, noise_slot=False)
    counts = sim.run(qc, shots=256).result().get_counts()

    assert counts, "Expected non-empty counts"
    for key, n in counts.items():
        assert n > 0
        out_bits, syn_bits = key.split()
        assert syn_bits[::-1] == expected_s0s1
        assert out_bits == expected_out
        if should_match_logical:
            assert out_bits == str(logical) * 3
