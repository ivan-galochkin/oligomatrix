"""Verify the CUDA restricted DP against matrices recorded from the research implementation."""

from hashlib import sha256, shake_256

import numpy as np

from oligomatrix import ApproximateEnergyCalculator, approximate_energy_matrix


# SHA-256 of little-endian, row-major float32 output from the original Mathews 2004
# CUDA kernels with a six-base skip limit. Both directions and the diagonal are included.
EXPECTED = {
    37: "1ef9f8e0c2c719c7f1a9e2843cac227656d86704b27a9c1a93b94f72b01158d6",
    60: "0a29f9a39c44e8de3fed56c9ea660b6e0db5b7ab2ae4c1c471a4a713c4cd503f",
    65: "3fd203deef9b010761490dbbc3caea09d32cba23502720a3395a9f7e368ea3f4",
}


def test_panel():
    lengths = (1, 4, 17, 40, 48, 59, 60)
    panel = []
    for i in range(20):
        length = lengths[i % len(lengths)]
        raw = shake_256(f"oligomatrix-cuda-{i}".encode("ascii")).digest(length)
        panel.append("".join("ACGT"[byte % 4] for byte in raw))
    return panel


def main():
    panel = test_panel()
    with np.testing.assert_raises(ValueError):
        ApproximateEnergyCalculator(temperature=64.5)
    for temperature, expected in EXPECTED.items():
        calculator = ApproximateEnergyCalculator(temperature=temperature)
        result = calculator.matrix(panel)
        assert result.shape == (20, 20) and result.dtype == np.float32
        actual = sha256(result.astype("<f4", copy=False).tobytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"{temperature} C: expected {expected}, got {actual}")

        # Reordering and duplicate strands must preserve both orientations of each pair.
        indices = [13, 6, 12, 5, 6, 0]
        subset = [panel[i] for i in indices]
        reference = result[np.ix_(indices, indices)].copy()
        np.testing.assert_array_equal(calculator.matrix(subset), reference)
        np.testing.assert_array_equal(approximate_energy_matrix(subset, temperature=temperature), reference)
        np.testing.assert_array_equal(result[np.ix_(indices, indices)], reference)
        assert calculator.matrix([]).shape == (0, 0)
        for invalid in ("", "N", "C" * 61):
            with np.testing.assert_raises(ValueError):
                calculator.matrix([invalid])
        print(f"{temperature} C: 400 ordered energies match the research CUDA result bit for bit.")


if __name__ == "__main__":
    main()
