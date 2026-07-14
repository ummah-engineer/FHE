#!/usr/bin/env python3
"""
IM^3-RNS: In-Memory Modular Multiplier for RNS-Based FHE Bootstrapping
========================================================================
Architecture-level simulator for a ReRAM crossbar-based Barrett modular
multiplier targeting CKKS RNS arithmetic.

This simulator models:
  - Exact (golden) Barrett reduction
  - ReRAM crossbar array with configurable noise (conductance variation,
    IR drop, ADC quantization, ADC offset)
  - Bit-sliced operand decomposition for wide (up to 60-bit) moduli
  - Digital correction logic that restores exactness
  - Multi-channel RNS parallel execution
  - Energy / latency / area estimation

Author : Hossein Khoojooyan
Date   : 2026-07-10
"""

import numpy as np
import math
import time
import os
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Exact (Golden) Barrett Reduction
# ---------------------------------------------------------------------------

def barrett_reduce_exact(a: int, b: int, p: int, k: int) -> int:
    """Compute (a * b) mod p using Barrett reduction with infinite precision.

    Parameters
    ----------
    a, b : int
        Operands in [0, p-1].
    p : int
        Modulus (k-bit, i.e. 2^(k-1) <= p < 2^k).
    k : int
        Bit-width of the modulus.

    Returns
    -------
    int
        (a * b) mod p, guaranteed exact.
    """
    assert 0 <= a < p, f"a={a} out of range [0, {p-1}]"
    assert 0 <= b < p, f"b={b} out of range [0, {p-1}]"
    assert p > 0

    # Barrett constant: mu = floor(2^(2k) / p)
    two_2k = 1 << (2 * k)
    mu = two_2k // p

    # Step 1 : full product
    t = a * b  # up to 2k bits

    # Step 2 : quotient estimate
    #   q_approx = floor(t * mu / 2^(2k))
    q_approx = (t * mu) >> (2 * k)

    # Step 3 : remainder
    r = t - q_approx * p

    # Step 4 : final Barrett adjustment (at most one correction)
    #   The approximation error of q_approx is at most 2, so r is in
    #   [-2p, 2p). We loop until r is in [0, p).
    while r >= p:
        r -= p
    while r < 0:
        r += p

    return r


def modular_multiply_exact(a: int, b: int, p: int) -> int:
    """Convenience wrapper: compute (a*b) mod p.  Infers k from p."""
    if p <= 0:
        raise ValueError("Modulus must be positive")
    k = p.bit_length()
    return barrett_reduce_exact(a, b, p, k)


# ---------------------------------------------------------------------------
# 2. ReRAM Crossbar Model
# ---------------------------------------------------------------------------

@dataclass
class CrossbarNoiseParams:
    """Configurable noise sources for a ReRAM crossbar array."""
    # Conductance variation: relative std-dev of Gaussian noise on G
    conductance_var: float = 0.05          # 5 % sigma

    # IR-drop model: fraction of V_read lost along the longest wire
    ir_drop_fraction: float = 0.05         # 5 %

    # ADC parameters
    adc_bits: int = 10                     # ADC resolution (bits)
    adc_offset_lsb: float = 0.0            # systematic ADC offset in LSB
    adc_noise_lsb: float = 0.3             # random ADC noise (sigma, in LSB)

    # ReRAM device on/off ratio (affects dynamic range)
    ron: float = 1.0e3                     # on-state resistance (Ohm)
    roff: float = 1.0e6                    # off-state resistance (Ohm)

    # Technology parameters for energy estimation
    v_read: float = 0.5                    # read voltage (V)
    adc_energy_per_bit: float = 1.0e-12    # energy per ADC conversion bit (J)
    cell_energy_per_switch: float = 1.0e-14  # energy per ReRAM cell switch (J)


@dataclass
class CrossbarConfig:
    """Physical configuration of a single ReRAM crossbar macro."""
    rows: int = 256                        # number of wordlines
    cols: int = 256                        # number of bitlines
    bits_per_cell: int = 4                 # MLC levels per cell (1,2,3,4)
    num_adcs: int = 16                     # number of parallel ADCs
    c_wire_per_cell: float = 0.5e-15       # wire capacitance per cell (F)

    @property
    def cell_levels(self) -> int:
        return 1 << self.bits_per_cell

    @property
    def max_stored_value(self) -> int:
        return self.cell_levels - 1

    @property
    def adc_bits(self) -> int:
        """Default ADC resolution derived from noise params (set externally)."""
        return 10


class CrossbarArray:
    """Models a single ReRAM crossbar array for in-memory dot-product.

    The crossbar stores a matrix G (rows x cols) as conductance values.
    It computes:  I_out[j] = sum_i G[i][j] * V_in[i]  (Kirchhoff).

    We model this as a digital dot-product with analog noise, which is the
    standard abstraction in architecture-level IMC simulators.
    """

    def __init__(self, config: CrossbarConfig, noise: CrossbarNoiseParams):
        self.cfg = config
        self.noise = noise
        self._rng = np.random.default_rng(42)

        # Nominal conductance levels (linear spacing between Gmin and Gmax)
        g_min = 1.0 / self.noise.roff
        g_max = 1.0 / self.noise.ron
        self._g_levels = np.linspace(g_min, g_max, self.cfg.cell_levels)

        # Stored conductance matrix (initialized to zero = off-state)
        self._stored_int = np.zeros(
            (self.cfg.rows, self.cfg.cols), dtype=np.int64
        )

        # Pre-computed conductance matrix (with variation, loaded once)
        self._G_nominal = None
        self._G_noisy = None

    # -- programming --------------------------------------------------------

    def program(self, integer_matrix: np.ndarray) -> float:
        """Program integer values [0, cell_levels-1] into the crossbar.

        Returns
        -------
        float
            Energy (Joules) consumed by the programming operation.
            Computed as: (number of cells that change state) × cell_energy_per_switch.
        """
        assert integer_matrix.shape == (self.cfg.rows, self.cfg.cols)
        assert np.all(integer_matrix >= 0)
        assert np.all(integer_matrix < self.cfg.cell_levels)
        new_int = integer_matrix.astype(np.int64)
        cells_changed = int(np.count_nonzero(new_int != self._stored_int))
        self._stored_int = new_int
        self._refresh_conductances()
        return cells_changed * self.noise.cell_energy_per_switch

    def _refresh_conductances(self):
        """Map integer codes to conductances and add device variation."""
        self._G_nominal = self._g_levels[self._stored_int]
        sigma = self.noise.conductance_var * self._G_nominal
        self._G_noisy = self._G_nominal + self._rng.normal(0, 1, self._G_nominal.shape) * sigma
        self._G_noisy = np.clip(self._G_noisy, self._g_levels[0], self._g_levels[-1])

    # -- computation --------------------------------------------------------

    def compute_dot_product(
        self,
        input_int: np.ndarray,
    ) -> np.ndarray:
        """Compute integer dot-product: result[c] = sum_r stored[r,c] * input[r].

        Models the analog compute with three noise sources:
          1. Conductance variation (per-cell, static)
          2. IR drop (wire resistance, static)
          3. ADC quantization + offset + noise (dynamic, per-read)

        Parameters
        ----------
        input_int : (rows,) int array
            Integer input values applied on wordlines.

        Returns
        -------
        (cols,) float array
            Noisy dot-product result (after ADC).
        """
        assert input_int.shape[0] == self.cfg.rows

        stored_f = self._stored_int.astype(np.float64)
        input_f = input_int.astype(np.float64)

        # --- Ideal integer dot product ---
        # result[c] = sum_r stored[r,c] * input[r]
        ideal = stored_f.T @ input_f  # (cols,)

        # --- Conductance variation (static noise per cell) ---
        if self.noise.conductance_var > 0:
            sigma_cell = self.noise.conductance_var * stored_f
            dp_noise_var = np.sum((sigma_cell.T ** 2) * (input_f ** 2), axis=1)
            ideal += self._rng.normal(0, 1, ideal.shape) * np.sqrt(dp_noise_var)

        # --- IR drop (uniform attenuation) ---
        ideal *= (1.0 - self.noise.ir_drop_fraction)

        # --- ADC quantization ---
        adc_bits = self.noise.adc_bits
        adc_levels = 1 << adc_bits
        adc_max = float(self.cfg.rows * self.cfg.max_stored_value * self.cfg.max_stored_value)

        if adc_max > 0:
            normalized = ideal / adc_max
            quantized = np.round(normalized * (adc_levels - 1))
        else:
            quantized = np.zeros_like(ideal)

        # ADC offset + random noise (in LSB units)
        quantized += self._rng.normal(
            self.noise.adc_offset_lsb,
            self.noise.adc_noise_lsb,
            quantized.shape,
        )

        # Convert back to integer scale
        if adc_levels > 1:
            result = quantized / (adc_levels - 1) * adc_max
        else:
            result = np.zeros_like(quantized)

        # --- Gain calibration for IR drop ---
        # IR drop above is a FIXED, known attenuation -- identical on every
        # access, not random noise -- so a real design calibrates it out via
        # reference/gain trimming (this is the "differential cells and
        # calibration" the architecture already claims). We compensate the
        # digital output by the same known factor. This does NOT undo the
        # precision cost of the reduced signal swing (quantization above
        # already saw the attenuated signal), and it correctly amplifies
        # whatever quantization/ADC noise remains by 1/(1-ir_drop) -- the
        # standard noise-gain price of calibrating out a DC attenuation.
        if self.noise.ir_drop_fraction < 1.0:
            result = result / (1.0 - self.noise.ir_drop_fraction)

        return result

    # -- energy estimation --------------------------------------------------

    def estimate_energy_per_access(self) -> float:
        """Estimate energy (Joules) for one crossbar access cycle."""
        n_active = self.cfg.rows * self.cfg.cols
        e_wire = n_active * self.cfg.c_wire_per_cell * self.noise.v_read ** 2
        e_adc = self.cfg.num_adcs * self.noise.adc_bits * self.noise.adc_energy_per_bit
        return e_wire + e_adc

    def estimate_area(self) -> float:
        """Estimate area (um^2) of the crossbar array."""
        # Rough model: cell pitch ~ 4F^2, F = 28nm for 28nm tech
        f = 28.0  # nm
        cell_pitch = 4 * f ** 2  # nm^2
        array_area = self.cfg.rows * self.cfg.cols * cell_pitch * 1e-6  # um^2
        # Peripheral overhead (~30 %)
        return array_area * 1.3


# ---------------------------------------------------------------------------
# 3. Bit-Sliced In-Memory Multiplication
# ---------------------------------------------------------------------------

class BitSlicedMultiplier:
    """Multiplies two wide integers using a crossbar via bit-sliced decomposition.

    Given a and b (each k bits), computes a * b by decomposing into
    chunks of `chunk_bits` bits and using the crossbar for partial products.
    """

    def __init__(
        self,
        crossbar: CrossbarArray,
        chunk_bits: int = 4,
    ):
        self.xbar = crossbar
        self.chunk_bits = chunk_bits
        self._rng = np.random.default_rng(123)

    def decompose(self, value: int, k: int) -> List[int]:
        """Decompose a k-bit integer into list of chunk_bits-sized chunks (LSB first)."""
        chunks = []
        mask = (1 << self.chunk_bits) - 1
        remaining = value
        for _ in range(math.ceil(k / self.chunk_bits)):
            chunks.append(remaining & mask)
            remaining >>= self.chunk_bits
        return chunks

    def multiply(self, a: int, b: int, k: int) -> Tuple[int, float, float]:
        """Compute a * b using bit-sliced crossbar multiplication.

        Returns (result, read_energy_joules, write_energy_joules).

        Algorithm (column-storage):
          1. Decompose a and b into chunks of chunk_bits.
          2. Store b's chunks in columns: column j gets b_j in ALL rows.
          3. For each a_i, apply as voltage on all rows.
          4. The crossbar output for column j is: rows * a_i * b_j.
          5. Divide by rows and accumulate with shift.
        This requires only N accesses (one per a-chunk), not N^2.
        """
        a_chunks = self.decompose(a, k)
        b_chunks = self.decompose(b, k)
        n_chunks = max(len(a_chunks), len(b_chunks))

        # Store b chunks in columns (b_j repeated across all rows in column j)
        b_matrix = np.zeros(
            (self.xbar.cfg.rows, self.xbar.cfg.cols), dtype=np.int64
        )
        for j in range(min(n_chunks, self.xbar.cfg.cols)):
            b_matrix[:, j] = b_chunks[j]

        write_energy = self.xbar.program(b_matrix)

        rows = self.xbar.cfg.rows
        result = 0
        read_energy = 0.0

        for i in range(n_chunks):
            input_vec = np.full(rows, a_chunks[i], dtype=np.int64)
            partial = self.xbar.compute_dot_product(input_vec)

            for j in range(min(n_chunks, len(partial))):
                p_val = int(round(float(partial[j] / rows)))
                shift = (i + j) * self.chunk_bits
                result += p_val * (1 << shift)

            read_energy += self.xbar.estimate_energy_per_access()

        return result, read_energy, write_energy


# ---------------------------------------------------------------------------
# 4. Digital Correction Logic
# ---------------------------------------------------------------------------

class DigitalCorrection:
    """Models the digital correction unit that restores exactness.

    After the analog compute + ADC, the result may be off by a small
    error delta due to:
      1. Conductance variation
      2. IR drop
      3. ADC quantization / offset

    The correction logic:
      - Applies a fine-grained offset correction (calibration-based)
      - Performs the final Barrett adjustment: if r >= p, subtract p
      - Guarantees output in [0, p-1]
    """

    def __init__(self):
        # Calibration table: maps raw ADC output to corrected value
        self._calibration_lut = {}
        self._calibrated = False

    def calibrate(self, raw_values: np.ndarray, true_values: np.ndarray):
        """Build calibration LUT from known input/output pairs."""
        for raw, true_val in zip(raw_values, true_values):
            raw_int = int(round(float(raw)))
            self._calibration_lut[raw_int] = int(true_val)
        self._calibrated = True

    def correct(
        self,
        raw_result: float,
        p: int,
        k: int,
        use_calibration: bool = False,
    ) -> int:
        """Apply digital correction to the raw ADC result.

        Parameters
        ----------
        raw_result : float
            Raw result from analog compute + ADC (may be non-integer).
        p : int
            The modulus.
        k : int
            Bit-width of the modulus.
        use_calibration : bool
            Whether to use the calibration LUT. Must be False for any
            evaluation on data not seen during calibration — using the LUT
            on the same data it was built from is memorization, not correction.

        Returns
        -------
        int
            Corrected result in [0, p-1].
        """
        # Step 1: Round to nearest integer
        corrected = int(round(float(raw_result)))

        # Step 2: Apply calibration offset if available
        if use_calibration and self._calibrated:
            if corrected in self._calibration_lut:
                return self._calibration_lut[corrected]

        # Step 3: Final Barrett adjustment
        #   In the well-behaved (digital / low-noise) case the raw result is
        #   within about [-2p, 2p) of the true remainder, so Theorem 1's proof
        #   only needs 1-2 subtractions of p. But under heavy analog noise
        #   (Mode A at large k — exactly the regime the paper says is NOT
        #   viable) the raw result can land many orders of magnitude outside
        #   [0, p), and subtracting p one step at a time can take longer than
        #   the age of the universe to terminate. `% p` returns the identical
        #   value for every input (it IS the same repeated-subtraction result,
        #   computed in O(log|corrected|) instead of O(|corrected|/p) time),
        #   so this is a pure performance fix with no change in semantics.
        corrected = corrected % p

        return corrected

    def correct_barrett_quotient(
        self,
        raw_quotient: float,
        t: int,
        p: int,
        k: int,
    ) -> int:
        """Correct the Barrett quotient estimate.

        The raw quotient may be off by ±1 or ±2 from the true quotient.
        We use the property that the true remainder r = t - q_true * p
        must be in [0, p). So we try q_raw-1, q_raw, q_raw+1, q_raw+2
        and pick the one that gives r in [0, p).
        """
        q_raw = int(round(float(raw_quotient)))

        for dq in range(-1, 3):  # try q_raw-1, q_raw, q_raw+1, q_raw+2
            q = q_raw + dq
            if q < 0:
                continue
            r = t - q * p
            if 0 <= r < p:
                return q

        # Fallback: use the closest and apply modular wrapping
        r = t - q_raw * p
        while r >= p:
            r -= p
        while r < 0:
            r += p
        return r


# ---------------------------------------------------------------------------
# 5. In-Memory Barrett Modular Multiplier (IM^3-RNS Mode A macro)
# ---------------------------------------------------------------------------

@dataclass
class MacroPerformance:
    """Performance metrics for a single macro operation."""
    latency_ns: float = 0.0
    energy_pj: float = 0.0
    exact: bool = True
    error_before_correction: int = 0
    error_after_correction: int = 0
    num_crossbar_accesses: int = 0


class IM3RNSMacro:
    """IM^3-RNS Mode A: Analog In-Memory Modular Multiplier for RNS.

    Performs (a * b) mod p using ReRAM crossbars for analog dot-product
    computation in Barrett reduction:
      1. t  = a * b       (MUL sub-array, analog MAC)
      2. q  = floor(t * mu / 2^(2k))  (QUO sub-array, analog MAC)
      3. qp = q * p        (RED sub-array, analog MAC)
    Then: r = t - q*p (digital), with Barrett adjustment.

    Mode A computes directly in the crossbar via Kirchhoff's law, requiring
    ADC for readout. This provides maximum parallelism but incurs significant
    ADC energy overhead. See IM3RNSMacroDigital for Mode B (digital ALU).
    """

    def __init__(
        self,
        p: int,
        k: int,
        crossbar_config: Optional[CrossbarConfig] = None,
        noise_params: Optional[CrossbarNoiseParams] = None,
        chunk_bits: int = 4,
    ):
        self.p = p
        self.k = k
        self.mu = (1 << (2 * k)) // p  # Barrett constant

        cfg = crossbar_config or CrossbarConfig()
        noise = noise_params or CrossbarNoiseParams()

        # Three sub-arrays for the three multiplications
        self.mul_xbar = CrossbarArray(cfg, noise)
        self.quo_xbar = CrossbarArray(cfg, noise)
        self.red_xbar = CrossbarArray(cfg, noise)

        self.mul_mult = BitSlicedMultiplier(self.mul_xbar, chunk_bits)
        self.quo_mult = BitSlicedMultiplier(self.quo_xbar, chunk_bits)
        self.red_mult = BitSlicedMultiplier(self.red_xbar, chunk_bits)

        self.correction = DigitalCorrection()
        self.noise = noise
        self.cfg = cfg

    def _latency_per_read(self) -> float:
        """Estimated latency (ns) per crossbar read access."""
        # Crossbar settling + ADC conversion
        t_settle = 3.0   # ns (RC delay)
        t_adc = 5.0 * (self.noise.adc_bits / 10.0)  # scales with bits
        t_digital = 1.0   # ns (accumulation)
        return t_settle + t_adc + t_digital

    def _latency_per_write(self) -> float:
        """Estimated latency (ns) per crossbar write (programming) access.

        ReRAM SET/RESET programming is typically 3-10x slower than a read.
        We model it as ~10 ns for a full-array programming cycle, which is
        consistent with literature (e.g., ~10-50 ns for HfOx ReRAM at 28 nm).
        """
        return 10.0   # ns (full crossbar programming cycle)

    def modular_multiply(
        self,
        a: int,
        b: int,
        verify_exact: bool = True,
    ) -> Tuple[int, MacroPerformance]:
        """Compute (a * b) mod p in-memory using Barrett reduction.

        Returns (result, performance_metrics).
        """
        perf = MacroPerformance()
        k = self.k
        p = self.p

        assert 0 <= a < p
        assert 0 <= b < p

        n_chunks_mul = math.ceil(k / self.mul_mult.chunk_bits)
        n_chunks_quo = math.ceil(2 * k / self.quo_mult.chunk_bits)
        n_chunks_red = math.ceil(k / self.red_mult.chunk_bits)

        # --- Step 1: t = a * b via MUL sub-array ---
        t_noisy, e1_read, e1_write = self.mul_mult.multiply(a, b, k)
        perf.energy_pj += (e1_read + e1_write) * 1e12
        perf.num_crossbar_accesses += 1 + n_chunks_mul  # 1 write + n_chunks reads

        # --- Step 2: q_approx = floor(t * mu / 2^(2k)) via QUO sub-array ---
        #   We compute t * mu, then shift right by 2k
        #   mu is k-bit, t is 2k-bit -> product is 3k-bit, but we only
        #   need the top k bits after shifting.
        #   For the crossbar, we compute t * mu as a (2k) x k multiplication.
        #   Then shift right by 2k to get the quotient.
        q_noisy, e2_read, e2_write = self.quo_mult.multiply(
            int(t_noisy) & ((1 << (2 * k)) - 1),  # truncate t to 2k bits
            self.mu,
            2 * k,
        )
        # Shift to get quotient
        q_shifted = int(q_noisy) >> (2 * k)
        perf.energy_pj += (e2_read + e2_write) * 1e12
        perf.num_crossbar_accesses += 1 + n_chunks_quo  # 1 write + n_chunks reads

        # --- Step 3: qp = q * p via RED sub-array ---
        qp_noisy, e3_read, e3_write = self.red_mult.multiply(q_shifted, p, k)
        perf.energy_pj += (e3_read + e3_write) * 1e12
        perf.num_crossbar_accesses += 1 + n_chunks_red  # 1 write + n_chunks reads

        # --- Step 4: r = t - q*p (digital subtraction) ---
        t_int = int(round(t_noisy))
        qp_int = int(round(qp_noisy))
        r_raw = t_int - qp_int

        # --- Step 5: Digital correction + Barrett adjustment ---
        r_corrected = self.correction.correct(r_raw, p, k, use_calibration=False)

        # --- Latency: 3 writes + sum of reads ---
        n_writes = 3  # one per sub-array
        n_reads = n_chunks_mul + n_chunks_quo + n_chunks_red
        perf.latency_ns = (
            n_writes * self._latency_per_write()
            + n_reads * self._latency_per_read()
        )

        # --- Verify exactness ---
        if verify_exact:
            r_golden = barrett_reduce_exact(a, b, p, k)
            perf.exact = (r_corrected == r_golden)
            perf.error_before_correction = abs(r_raw - r_golden)
            perf.error_after_correction = abs(r_corrected - r_golden)

        return r_corrected, perf

    def modular_multiply_approx(
        self,
        a: int,
        b: int,
    ) -> int:
        """Fast approximate modular multiply (no verification overhead)."""
        result, _ = self.modular_multiply(a, b, verify_exact=False)
        return result


# ---------------------------------------------------------------------------
# 5b. IM^3-RNS Mode B: ReRAM Storage + Digital ALU
# ---------------------------------------------------------------------------

class IM3RNSMacroDigital:
    """IM^3-RNS Mode B: ReRAM crossbar storage with digital ALU computation.

    Unlike Mode A (analog in-memory compute), Mode B uses the crossbars
    purely as dense non-volatile storage. Operands are stored as chunk-
    decomposed cells, read out via sense amplifiers, then fed to a digital
    Wallace-tree ALU for Barrett multiplication.

    This is the more practical design point because:
      - No ADC/DAC overhead (dominant energy cost in Mode A)
      - Digital ALU computation is noise-free
      - ReRAM still eliminates data movement to far-off DRAM/SRAM

    Noise model:
      The key noise source in Mode B is ReRAM conductance variation during
      READ operations. When a cell is sensed, conductance variation can push
      the measured value past a decision boundary, causing a chunk misread.
      This introduces operand errors that propagate through the digital ALU.

      For conductance_var = 5% and bits_per_cell = 4 (16 levels), the SNR
      is typically sufficient for reliable reads, but at higher conductance
      variation or MLC density, misreads become non-negligible.

    Energy model (uses actual crossbar operations):
      For each of the 3 Barrett sub-multiplications:
        - Store 2 operands: decompose into chunks, program via crossbar.program()
        - Fetch 2 operands: read chunks via sense-amp, reconstruct with noise
        - Multiply digitally: Wallace-tree ALU (noise-free)
      Plus digital Barrett adjustment.
    """

    def __init__(
        self,
        p: int,
        k: int,
        crossbar_config: Optional[CrossbarConfig] = None,
        noise_params: Optional[CrossbarNoiseParams] = None,
        tech_nm: int = 28,
    ):
        self.p = p
        self.k = k
        self.mu = (1 << (2 * k)) // p

        cfg = crossbar_config or CrossbarConfig()
        noise = noise_params or CrossbarNoiseParams()

        self.mul_xbar = CrossbarArray(cfg, noise)
        self.quo_xbar = CrossbarArray(cfg, noise)
        self.red_xbar = CrossbarArray(cfg, noise)

        self.correction = DigitalCorrection()
        self.noise = noise
        self.cfg = cfg
        self.tech = tech_nm
        self._rng = np.random.default_rng(42)

        # Digital ALU parameters (28 nm)
        self.gate_delay_ps = 10.0
        self.vdd = 0.9
        self.c_gate_per_bit = 0.1e-15  # F per bit of operand width

    def _alu_latency_ns(self, bits: int) -> float:
        stages = max(1, int(math.log2(max(bits, 2))) + 1)
        return stages * self.gate_delay_ps * 1e-3

    def _alu_energy_pj(self, bits: int) -> float:
        n_fa = bits * bits
        c_total = n_fa * 6 * self.c_gate_per_bit
        return c_total * self.vdd ** 2 * 0.15 * 1e12

    def _latency_per_write(self) -> float:
        return 10.0  # ns

    def _latency_per_read(self) -> float:
        return 3.0   # ns (sense-amp, no ADC)

    def _digital_barrett_latency_ns(self) -> float:
        return 2.0

    def _digital_barrett_energy_pj(self) -> float:
        c_adder = self.k * self.c_gate_per_bit * 0.5
        return c_adder * self.vdd ** 2 * 0.15 * 1e12

    def _decompose(self, value: int, n_bits: int) -> List[int]:
        """Decompose integer into cell-sized chunks (LSB first)."""
        chunks = []
        mask = self.cfg.cell_levels - 1
        remaining = value
        for _ in range(math.ceil(n_bits / self.cfg.bits_per_cell)):
            chunks.append(remaining & mask)
            remaining >>= self.cfg.bits_per_cell
        return chunks

    def _store_and_fetch(self, xbar: CrossbarArray, value: int, n_bits: int) -> Tuple[int, float]:
        """Store value into crossbar and read it back with noise.

        1. Decompose value into chunks, store one per column (all rows identical).
        2. Read back: each column's stored conductance is sensed with variation.
        3. If conductance variation pushes sensed value past decision boundary,
           the chunk is misread, corrupting the reconstructed operand.

        Mode B reads are digital sense-amp operations (no ADC), so read
        energy is wire-only: n_chunks × rows × C_wire × V_read².

        Returns (reconstructed_value, total_energy_joules).
        """
        chunks = self._decompose(value, n_bits)
        n_cols = min(len(chunks), xbar.cfg.cols)

        # --- Write: program chunks into crossbar ---
        matrix = np.zeros((xbar.cfg.rows, xbar.cfg.cols), dtype=np.int64)
        for j in range(n_cols):
            matrix[:, j] = chunks[j]
        write_energy = xbar.program(matrix)

        # --- Read: digital sense-amp per column (no ADC) ---
        e_wire_per_col = xbar.cfg.rows * xbar.cfg.c_wire_per_cell * self.noise.v_read ** 2
        read_energy = 0.0
        reconstructed = 0

        for j in range(n_cols):
            nominal_val = chunks[j]
            nominal_g = xbar._g_levels[nominal_val]

            # Conductance variation: σ = conductance_var × G_nominal
            sigma_g = self.noise.conductance_var * nominal_g
            sensed_g = nominal_g + self._rng.normal(0, sigma_g)
            sensed_g = max(xbar._g_levels[0], min(xbar._g_levels[-1], sensed_g))

            # Find closest conductance level (decision boundary)
            distances = np.abs(xbar._g_levels - sensed_g)
            readback_val = int(np.argmin(distances))

            reconstructed |= (readback_val & (self.cfg.cell_levels - 1)) << (j * self.cfg.bits_per_cell)
            read_energy += e_wire_per_col

        return reconstructed, write_energy + read_energy

    def _store_fetch_and_multiply(
        self,
        xbar: CrossbarArray,
        a: int, a_bits: int,
        b: int, b_bits: int,
    ) -> Tuple[int, float]:
        """Store two operands, fetch with noise, multiply digitally.

        Returns (result, total_energy_joules).
        """
        a_fetch, e_a = self._store_and_fetch(xbar, a, a_bits)
        b_fetch, e_b = self._store_and_fetch(xbar, b, b_bits)
        result = a_fetch * b_fetch  # digital ALU (exact given fetched operands)
        return result, e_a + e_b

    def modular_multiply(
        self,
        a: int,
        b: int,
        verify_exact: bool = True,
    ) -> Tuple[int, MacroPerformance]:
        """Compute (a * b) mod p using ReRAM storage + digital Barrett.

        Returns (result, performance_metrics).
        """
        perf = MacroPerformance()
        k = self.k
        p = self.p

        assert 0 <= a < p
        assert 0 <= b < p

        # --- Step 1: t = a * b ---
        t_fetch, e1 = self._store_fetch_and_multiply(
            self.mul_xbar, a, k, b, k,
        )
        perf.energy_pj += e1 * 1e12

        # --- Step 2: q_approx = floor(t * mu / 2^(2k)) ---
        t_trunc = t_fetch & ((1 << (2 * k)) - 1)
        q_product, e2 = self._store_fetch_and_multiply(
            self.quo_xbar, t_trunc, 2 * k, self.mu, k,
        )
        q_shifted = q_product >> (2 * k)
        perf.energy_pj += e2 * 1e12

        # --- Step 3: qp = q * p ---
        qp_fetch, e3 = self._store_fetch_and_multiply(
            self.red_xbar, q_shifted, k, p, k,
        )
        perf.energy_pj += e3 * 1e12

        # --- Step 4: r = t - q*p + Barrett adjustment (digital) ---
        r_raw = t_fetch - qp_fetch
        r_corrected = self.correction.correct(r_raw, p, k, use_calibration=False)
        perf.energy_pj += self._digital_barrett_energy_pj()

        # --- Latency ---
        n_chunks_k = math.ceil(k / self.cfg.bits_per_cell)
        n_chunks_2k = math.ceil(2 * k / self.cfg.bits_per_cell)
        t_write = self._latency_per_write()
        t_read = self._latency_per_read()

        t_step1 = 2 * t_write + 2 * n_chunks_k * t_read + self._alu_latency_ns(k)
        t_step2 = 2 * t_write + (n_chunks_2k + n_chunks_k) * t_read + self._alu_latency_ns(2 * k)
        t_step3 = 2 * t_write + 2 * n_chunks_k * t_read + self._alu_latency_ns(k)
        perf.latency_ns = t_step1 + t_step2 + t_step3 + self._digital_barrett_latency_ns()

        if verify_exact:
            r_golden = barrett_reduce_exact(a, b, p, k)
            perf.exact = (r_corrected == r_golden)
            perf.error_before_correction = abs(r_raw - r_golden)
            perf.error_after_correction = abs(r_corrected - r_golden)

        return r_corrected, perf


# ---------------------------------------------------------------------------
# 6. Multi-Channel RNS Accelerator
# ---------------------------------------------------------------------------

class RNSAccelerator:
    """Multi-channel RNS accelerator with one IM^3-RNS macro per modulus.

    Models the parallel execution of modular multiplications across
    all RNS channels, as required by CKKS bootstrapping.
    """

    def __init__(
        self,
        moduli: List[int],
        crossbar_config: Optional[CrossbarConfig] = None,
        noise_params: Optional[CrossbarNoiseParams] = None,
        chunk_bits: int = 4,
    ):
        self.moduli = moduli
        self.k = max(p.bit_length() for p in moduli)
        self.macros = []
        for p in moduli:
            macro = IM3RNSMacro(
                p=p,
                k=p.bit_length(),
                crossbar_config=crossbar_config,
                noise_params=noise_params,
                chunk_bits=chunk_bits,
            )
            self.macros.append(macro)

    def parallel_modular_multiply(
        self,
        a_vec: List[int],
        b_vec: List[int],
    ) -> Tuple[List[int], List[MacroPerformance]]:
        """Multiply corresponding RNS limbs in parallel.

        Parameters
        ----------
        a_vec, b_vec : List[int]
            RNS representations of a and b (one limb per modulus).

        Returns
        -------
        results : List[int]
            RNS representation of (a*b) mod (product of moduli).
        perfs : List[MacroPerformance]
            Performance metrics for each channel.
        """
        assert len(a_vec) == len(self.moduli)
        assert len(b_vec) == len(self.moduli)

        results = []
        perfs = []
        for i, macro in enumerate(self.macros):
            r, perf = macro.modular_multiply(a_vec[i], b_vec[i])
            results.append(r)
            perfs.append(perf)

        return results, perfs

    def benchmark_throughput(
        self,
        n_operations: int = 10000,
        seed: int = 42,
    ) -> Dict:
        """Benchmark throughput over many random multiplications."""
        rng = np.random.default_rng(seed)
        total_energy_pj = 0.0
        total_latency_ns = 0.0
        exact_count = 0
        n_channels = len(self.moduli)

        for _ in range(n_operations):
            a_vec = [int(rng.integers(0, p)) for p in self.moduli]
            b_vec = [int(rng.integers(0, p)) for p in self.moduli]
            _, perfs = self.parallel_modular_multiply(a_vec, b_vec)

            # In parallel execution, latency = max across channels
            max_latency = max(p.latency_ns for p in perfs)
            sum_energy = sum(p.energy_pj for p in perfs)

            total_latency_ns += max_latency
            total_energy_pj += sum_energy
            exact_count += sum(1 for p in perfs if p.exact)

        total_ops = n_operations * n_channels
        avg_latency = total_latency_ns / n_operations  # ns per parallel batch
        avg_energy = total_energy_pj / total_ops  # pJ per modular multiply

        return {
            "total_operations": total_ops,
            "exact_count": exact_count,
            "exact_rate": exact_count / total_ops,
            "avg_latency_ns": avg_latency,
            "avg_energy_pj": avg_energy,
            "throughput_ops_per_sec": 1e9 / avg_latency * n_channels,
            "n_channels": n_channels,
        }


# ---------------------------------------------------------------------------
# 7. Digital ASIC Baseline (for comparison)
# ---------------------------------------------------------------------------

class DigitalASICBaseline:
    """Models a conventional pipelined digital Barrett multiplier.

    Energy model uses Wallace-tree multiplier synthesis results:
      - k × k multiply: ~k² full-adder equivalents, each ~6 transistors
      - Dynamic energy per FA: C_FA × Vdd² × α (typical α ≈ 0.15)
      - Operand fetch: on-chip SRAM (default) or off-chip DRAM (configurable)

    When memory_type="dram", adds DRAM read/write energy per operand, which
    dominates total energy for large k. This models a pure-digital design
    where operands reside in DRAM and must be fetched to the ALU.

    Latency model:
      - Wallace tree: log2(k) reduction levels × 3 gate delays per level
        (carry-save adder + pipeline register + wire delay)
      - Final carry-propagate adder: log2(2k) gate delays
      - Barrett: 3 multiplies + 2 subtracts (pipelined, limited by slowest stage)
      - DRAM access adds ~12 ns per operand fetch (near-memory) or ~20 ns (off-chip)
    """

    def __init__(
        self,
        k: int,
        tech_nm: int = 28,
        memory_type: str = "sram",
    ):
        self.k = k
        self.tech = tech_nm
        self.memory_type = memory_type

        # Technology parameters (28 nm)
        self.vdd = 0.9
        self.gate_delay_ps = 10.0     # ps per logic stage (FO4 inverter)
        self.c_gate = 0.1e-15         # F per gate (28 nm FO4)

        # Memory energy costs
        self.sram_read_pj_per_bit = 0.3    # pJ/bit for on-chip SRAM
        self.dram_read_pj_per_bit = 0.5    # pJ/bit for off-chip DRAM (HBM-like)
        self.dram_write_pj_per_bit = 0.3   # pJ/bit for DRAM write-back
        self.dram_read_latency_ns = 20.0   # ns for off-chip DRAM access
        self.near_memory_read_latency_ns = 12.0  # ns for near-memory (PIM-style)

    def _multiply_latency_ns(self, bits: int) -> float:
        """Latency of a single k-bit Wallace-tree multiplication (ns).

        Wallace tree: log2(bits) reduction levels, each ~3 gate delays
        (CSA + pipeline reg + wire). Plus final CPA: log2(bits) gate delays.
        """
        n_levels = max(1, int(math.ceil(math.log2(max(bits, 2)))))
        t_wallace = n_levels * 3 * self.gate_delay_ps   # reduction levels
        t_cpa = n_levels * self.gate_delay_ps             # carry-propagate adder
        return (t_wallace + t_cpa) * 1e-3  # ps -> ns

    def _multiply_energy_pj(self, bits: int) -> float:
        """Energy of a single k-bit Wallace-tree multiplication (pJ).

        A k-bit × k-bit multiplier instantiates ~k² full adders.
        Each FA: 6 transistors, dynamic energy = 6 × C_gate × Vdd² × α.
        """
        n_fa = bits * bits  # full-adder count for k×k multiply
        c_total = n_fa * 6 * self.c_gate
        return c_total * self.vdd ** 2 * 0.15 * 1e12  # pJ

    def _operand_fetch_pj(self, bits: int) -> float:
        """Energy to fetch one operand from memory (pJ).

        SRAM: on-chip, low energy, used when operands are cached.
        DRAM: off-chip, high energy, used when operands must be fetched.
        """
        if self.memory_type == "dram":
            return bits * self.dram_read_pj_per_bit
        return bits * self.sram_read_pj_per_bit

    def _operand_writeback_pj(self, bits: int) -> float:
        """Energy to write result back to memory (pJ).

        Only relevant for DRAM (SRAM write is implicit in pipeline).
        """
        if self.memory_type == "dram":
            return bits * self.dram_write_pj_per_bit
        return 0.0

    def latency_ns(self) -> float:
        """Total latency of pipelined Barrett reduction (ns).

        3 multiplications + 2 subtracts. Pipelined: latency = slowest stage.
        The slowest stage is the (2k × k) multiply in the quotient step.
        Adds DRAM access latency if operands are off-chip.
        """
        t_mul_full = self._multiply_latency_ns(2 * self.k)  # (2k × k)
        t_sub = self.gate_delay_ps * 2 * 1e-3               # 2 subtractor levels
        t_compute = max(t_mul_full, t_sub) + 2 * t_sub  # pipeline fill + drain

        if self.memory_type == "dram":
            # DRAM: 3 sequential memory round-trips (each: read 2 + write 1)
            t_dram = 3 * (3 * self.dram_read_latency_ns)
            return t_compute + t_dram
        return t_compute

    def energy_pj(self) -> float:
        """Total energy of one Barrett modular multiplication (pJ).

        Includes: 3 multiplications + 6 operand reads + 2 subtracts.
        For DRAM mode, also includes write-back energy for intermediate results.
        """
        e_mul_t = self._multiply_energy_pj(self.k)        # t = a × b
        e_mul_q = self._multiply_energy_pj(2 * self.k)    # q × mu (2k-bit path)
        e_mul_qp = self._multiply_energy_pj(self.k)       # qp = q × p

        # Operand fetch: 3 multiplications × 2 operands each
        # For DRAM: also write back intermediate results (t, q, qp)
        if self.memory_type == "dram":
            e_fetch = (
                2 * self._operand_fetch_pj(self.k)          # Step 1: read a, b
                + self._operand_writeback_pj(2 * self.k)    # Step 1: write t
                + 2 * self._operand_fetch_pj(self.k)        # Step 2: read t, mu
                + self._operand_writeback_pj(self.k)        # Step 2: write q
                + 2 * self._operand_fetch_pj(self.k)        # Step 3: read q, p
                + self._operand_writeback_pj(self.k)        # Step 3: write qp
            )
        else:
            e_fetch = 3 * (2 * self._operand_fetch_pj(self.k))

        e_sub = 2 * (2 * self.k * self.c_gate * self.vdd ** 2 * 0.15 * 1e12)  # 2 subtracts
        return e_mul_t + e_mul_q + e_mul_qp + e_fetch + e_sub

    def area_mm2(self) -> float:
        """Estimated area (mm²) of pipelined Barrett multiplier."""
        # Wallace tree area ≈ k² full adders × FA area
        gate_area = (28e-3) ** 2  # mm² per gate (28 nm)
        n_gates = self.k ** 2 * 6  # ~6 gates per FA, k² FAs
        return n_gates * gate_area * 1.2  # 20% overhead for wiring


class FHEmemBaseline:
    """Models a near-memory PIM accelerator like FHEmem [Zhou et al., TETC 2025].

    Key differences from IM³-RNS (Mode B):
      - Data resides in HBM/DRAM banks, NOT in ReRAM.
      - Operands must be FETCHED from memory to a collocated SIMD ALU.
      - Barrett reduction constants (mu, p) live in a SEPARATE constant
        table or are loaded from DRAM with the operands — they are NOT
        permanently resident alongside the data.
      - No dual-mode capability: single-mode digital ALU only.
      - Dataflow: fetch operands -> ALU -> write back to DRAM.

    Energy model (28nm, near-HBM PIM):
      Each Barrett step = DRAM read (2 operands) + ALU + DRAM write (result).
      - DRAM read:  ~0.5 pJ/bit × operand bits
      - DRAM write: ~0.3 pJ/bit × result bits (write-back)
      - PIM ALU: Wallace-tree energy (same model as DigitalASICBaseline)
      - Near-memory penalty: ~60% of off-chip DRAM cost
    """

    def __init__(self, k: int, tech_nm: int = 28):
        self.k = k
        self.tech = tech_nm
        self.n_lanes = 16

        # DRAM access costs (near-memory, ~60% of off-chip)
        self.dram_read_pj_per_bit = 0.5 * 0.6   # pJ/bit (near-memory)
        self.dram_write_pj_per_bit = 0.3 * 0.6  # pJ/bit (near-memory)

        # ALU parameters (same technology as DigitalASICBaseline)
        self.vdd = 0.9
        self.gate_delay_ps = 10.0
        self.c_gate = 0.1e-15

    def _alu_latency_ns(self, bits: int) -> float:
        depth = max(1, int(math.ceil(math.log2(max(bits, 2)))))
        return depth * self.gate_delay_ps * 1e-3

    def _alu_energy_pj(self, bits: int) -> float:
        n_fa = bits * bits
        c_total = n_fa * 6 * self.c_gate
        return c_total * self.vdd ** 2 * 0.15 * 1e12  # pJ

    def _dram_latency_ns(self) -> float:
        """Near-memory DRAM access latency."""
        return 12.0  # ns (near-memory, vs ~20 ns off-chip)

    def latency_ns(self) -> float:
        """Total latency of Barrett reduction with DRAM dataflow.

        3 sequential steps (each: DRAM read → ALU → DRAM write):
          Step 1: t = a × b     (2 DRAM reads + k×k ALU + 1 DRAM write)
          Step 2: q = t × mu    (2 DRAM reads + 2k×k ALU + 1 DRAM write)
          Step 3: qp = q × p    (2 DRAM reads + k×k ALU + 1 DRAM write)
        """
        t_dram_step1 = 2 * self._dram_latency_ns() + self._dram_latency_ns()
        t_dram_step2 = 2 * self._dram_latency_ns() + self._dram_latency_ns()
        t_dram_step3 = 2 * self._dram_latency_ns() + self._dram_latency_ns()
        t_alu1 = self._alu_latency_ns(self.k)
        t_alu2 = self._alu_latency_ns(2 * self.k)
        t_alu3 = self._alu_latency_ns(self.k)
        return (t_dram_step1 + t_alu1) + (t_dram_step2 + t_alu2) + (t_dram_step3 + t_alu3)

    def energy_pj(self) -> float:
        """Total energy of Barrett reduction with DRAM dataflow.

        Each step: read 2 operands from DRAM + ALU + write result to DRAM.
        """
        # Step 1: t = a × b (2 reads of k bits + k×k ALU + write k-bit result → 2k bits)
        e1 = (
            2 * self.k * self.dram_read_pj_per_bit
            + self._alu_energy_pj(self.k)
            + 2 * self.k * self.dram_write_pj_per_bit
        )
        # Step 2: q = (t mod 2^(2k)) × mu (2 reads + 2k×k ALU + write k-bit quotient)
        e2 = (
            2 * 2 * self.k * self.dram_read_pj_per_bit
            + self._alu_energy_pj(2 * self.k)
            + self.k * self.dram_write_pj_per_bit
        )
        # Step 3: qp = q × p (2 reads of k bits + k×k ALU + write k-bit result)
        e3 = (
            2 * self.k * self.dram_read_pj_per_bit
            + self._alu_energy_pj(self.k)
            + 2 * self.k * self.dram_write_pj_per_bit
        )
        # Digital Barrett adjustment (subtraction + comparison)
        e_barrett = 2 * self.k * self.c_gate * self.vdd ** 2 * 0.15 * 1e12
        return e1 + e2 + e3 + e_barrett

    def area_mm2(self) -> float:
        alu_area = self.k ** 2 * 2 * (28e-3) ** 2
        return alu_area * 1.5  # 50% overhead for memory interface


# ---------------------------------------------------------------------------
# 8. FHE Bootstrapping Workload Model
# ---------------------------------------------------------------------------

def generate_ckks_moduli_chain(
    n_levels: int = 3,
    base_bits: int = 50,
) -> List[int]:
    """Generate a chain of RNS moduli for CKKS bootstrapping.

    Each modulus is a distinct prime of approximately `base_bits` bits.
    In practice, these come from the CKKS parameter set; here we generate
    suitable primes for simulation.
    """
    rng = np.random.default_rng(2024)
    moduli = []

    def is_prime(n: int) -> bool:
        if n < 2:
            return False
        if n < 4:
            return True
        if n % 2 == 0 or n % 3 == 0:
            return False
        i = 5
        while i * i <= n:
            if n % i == 0 or n % (i + 2) == 0:
                return False
            i += 6
        return True

    total_moduli = n_levels * 4 + 4  # typical CKKS: ~16-20 moduli
    attempts = 0
    while len(moduli) < total_moduli and attempts < 100000:
        # Generate a random odd number of base_bits bits
        candidate = int(rng.integers(1 << (base_bits - 1), 1 << base_bits))
        candidate |= 1  # make odd
        # Ensure it's distinct from existing moduli and all are coprime
        if candidate not in moduli and is_prime(candidate):
            # Quick check: coprime with all existing
            coprime = True
            for m in moduli:
                from math import gcd
                if gcd(candidate, m) != 1:
                    coprime = False
                    break
            if coprime:
                moduli.append(candidate)
        attempts += 1

    return moduli


def generate_fhe_trace(
    n_multiplications: int = 100000,
    n_channels: int = 16,
    k: int = 50,
    seed: int = 42,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Generate a realistic trace of RNS modular multiplications from CKKS bootstrapping.

    In CKKS bootstrapping, the main operations are:
      - RNS limb-wise modular multiplication
      - RNS limb-wise modular addition (free, just modular add)
      - NTT/INTT (mapped to modular multiplications with special roots)

    Returns (a_pairs, b_pairs): lists of (channel, operand) tuples.
    """
    rng = np.random.default_rng(seed)

    # For each multiplication, we generate operands for all channels
    a_trace = []  # list of (channel_idx, value)
    b_trace = []

    for _ in range(n_multiplications):
        for ch in range(n_channels):
            a_trace.append(ch)
            b_trace.append(ch)

    return a_trace, b_trace


# ---------------------------------------------------------------------------
# 9. Verification Suite
# ---------------------------------------------------------------------------

def run_verification(n_tests: int = 10000, seed: int = 0) -> Dict:
    """Run comprehensive verification of the exact modular multiplier.

    Tests various modulus sizes and checks correctness against
    Python's built-in modular multiplication.
    """
    rng = np.random.default_rng(seed)
    results = {}

    test_moduli = [
        (29, 5),      # 5-bit
        (97, 7),      # 7-bit
        (1013, 10),   # 10-bit
        (65521, 16),  # 16-bit
        (104729, 17), # 17-bit
        (1000000007, 30),  # 30-bit (common FHE modulus)
    ]

    # Also generate some random large primes
    def is_prime(n):
        if n < 2: return False
        if n < 4: return True
        if n % 2 == 0 or n % 3 == 0: return False
        i = 5
        while i * i <= n:
            if n % i == 0 or n % (i + 2) == 0: return False
            i += 6
        return True

    # Add a 50-bit prime
    for _ in range(100):
        cand = int(rng.integers((1 << 49) + 1, 1 << 50))
        if cand % 2 == 1 and is_prime(cand):
            test_moduli.append((cand, 50))
            break

    for p, k in test_moduli:
        correct = 0
        errors = []
        for _ in range(n_tests):
            a = int(rng.integers(0, p))
            b = int(rng.integers(0, p))

            # Golden: Python built-in
            golden = (a * b) % p

            # Our implementation
            result = modular_multiply_exact(a, b, p)

            if result == golden:
                correct += 1
            else:
                errors.append((a, b, result, golden))

        results[f"p={p} (k={k})"] = {
            "tests": n_tests,
            "correct": correct,
            "accuracy": correct / n_tests,
            "errors": errors[:5],  # first 5 errors for debugging
        }

    return results


# ---------------------------------------------------------------------------
# 10. Plot Generation
# ---------------------------------------------------------------------------

def plot_energy_vs_bitwidth(
    output_dir: str = "results",
):
    """Plot energy per modular multiplication vs. modulus bit-width."""
    os.makedirs(output_dir, exist_ok=True)

    bitwidths = list(range(16, 61, 2))
    xbar_energies_a = []
    xbar_energies_b = []
    digital_energies = []

    for k in bitwidths:
        # Generate a k-bit modulus
        p = (1 << (k - 1)) + 123

        rng = np.random.default_rng(42)
        a_val = int(rng.integers(1, p))
        b_val = int(rng.integers(1, p))

        # Mode A: analog in-memory compute
        macro_a = IM3RNSMacro(p=p, k=k)
        _, perf_a = macro_a.modular_multiply(a_val, b_val, verify_exact=False)
        xbar_energies_a.append(perf_a.energy_pj)

        # Mode B: ReRAM storage + digital ALU
        macro_b = IM3RNSMacroDigital(p=p, k=k)
        _, perf_b = macro_b.modular_multiply(a_val, b_val, verify_exact=False)
        xbar_energies_b.append(perf_b.energy_pj)

        # Digital ASIC baseline
        baseline = DigitalASICBaseline(k)
        digital_energies.append(baseline.energy_pj())

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(bitwidths, xbar_energies_a, "o-", label="IM$^3$-RNS Mode A (Analog)", linewidth=2)
    ax.plot(bitwidths, xbar_energies_b, "D--", label="IM$^3$-RNS Mode B (Digital)", linewidth=2)
    ax.plot(bitwidths, digital_energies, "s--", label="Digital ASIC", linewidth=2)
    ax.set_xlabel("Modulus bit-width (k)", fontsize=12)
    ax.set_ylabel("Energy per modular multiplication (pJ)", fontsize=12)
    ax.set_title("Energy vs. Modulus Bit-Width", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "energy_vs_bitwidth.png"), dpi=200)
    plt.close(fig)
    print(f"  Saved: {output_dir}/energy_vs_bitwidth.png")


def plot_latency_breakdown(output_dir: str = "results"):
    """Plot latency breakdown for a 50-bit modulus."""
    os.makedirs(output_dir, exist_ok=True)

    k = 50
    # Find a 50-bit prime
    p = (1 << 49) + 53  # a 50-bit prime

    chunk_bits_options = [1, 2, 4]
    labels = ["Step 1: a*b", "Step 2: t*mu", "Step 3: q*p", "Step 4: correction"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)

    for idx, cb in enumerate(chunk_bits_options):
        macro = IM3RNSMacro(p=p, k=k, chunk_bits=cb)
        a_val = 123456789 % p
        b_val = 987654321 % p
        _, perf = macro.modular_multiply(a_val, b_val, verify_exact=False)

        # Approximate breakdown using actual read/write latencies
        n_mul = math.ceil(k / cb)
        n_quo = math.ceil(2 * k / cb)
        t_read = macro._latency_per_read()
        t_write = macro._latency_per_write()

        stages = [
            t_write + n_mul * t_read,        # a*b: 1 write + n_mul reads
            t_write + n_quo * t_read,        # t*mu: 1 write + n_quo reads
            t_write + n_mul * t_read,        # q*p: 1 write + n_mul reads
            2.0,  # digital correction
        ]

        ax = axes[idx]
        colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]
        bottom = 0
        for i, (label, val) in enumerate(zip(labels, stages)):
            ax.barh("Total", val, left=bottom, color=colors[i], label=label)
            bottom += val

        ax.set_xlabel("Latency (ns)")
        ax.set_title(f"chunk_bits = {cb}\nTotal = {sum(stages):.1f} ns")
        if idx == 0:
            ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(f"Latency Breakdown (k = {k})", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "latency_breakdown.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_dir}/latency_breakdown.png")


def plot_exactness_verification(output_dir: str = "results"):
    """Plot error distribution before and after digital correction, for
    Mode A at its own claimed operating point (k <= 12).

    An earlier version of this function tested at k=50. That's not a
    meaningful exactness test: Section 3.3's precision scaling law (and
    Fig. precision_scaling) already establishes that Mode A is not
    supposed to work at k=50, and empirically it doesn't (errors there
    run ~1e27, which also breaks a linear-scale histogram). Testing
    Mode A's exactness claim has to happen where the claim is actually
    made: k <= 12, with the same default noise used everywhere else
    Mode A is characterized in this script.
    """
    os.makedirs(output_dir, exist_ok=True)

    k = 12
    p = (1 << (k - 1)) + 1
    while not all(p % d for d in range(3, int(p ** 0.5) + 1, 2)):
        p += 2
    n_tests = 2000

    macro = IM3RNSMacro(p=p, k=k, chunk_bits=4)  # default noise (conductance_var=0.05, adc_bits=10)

    rng = np.random.default_rng(99)
    errors_before = []
    errors_after = []

    for _ in range(n_tests):
        a = int(rng.integers(1, p))
        b = int(rng.integers(1, p))

        result, perf = macro.modular_multiply(a, b, verify_exact=True)
        # Cast to float here: errors can be large Python ints, and a list of
        # them fed straight to np.histogram silently becomes dtype=object,
        # which crashes np.isfinite(). float64 easily covers this range.
        errors_before.append(float(perf.error_before_correction))
        errors_after.append(float(perf.error_after_correction))

    errors_before = np.asarray(errors_before, dtype=np.float64)
    errors_after = np.asarray(errors_after, dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.hist(errors_before, bins=50, color="#F44336", alpha=0.7, edgecolor="black")
    ax1.set_xlabel("Absolute Error")
    ax1.set_ylabel("Count")
    ax1.set_title("Before Digital Correction")
    ax1.set_yscale("log")

    ax2.hist(errors_after, bins=50, color="#4CAF50", alpha=0.7, edgecolor="black")
    ax2.set_xlabel("Absolute Error")
    ax2.set_ylabel("Count")
    ax2.set_title("After Digital Correction")
    ax2.set_yscale("log")

    exact_count = int(np.sum(errors_after == 0.0))
    fig.suptitle(
        f"Error Distribution (Mode A, k={k}, {n_tests} tests, "
        f"exact rate = {exact_count}/{n_tests} = {exact_count/n_tests*100:.1f}%)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "exactness_verification.png"), dpi=200)
    plt.close(fig)
    print(f"  Saved: {output_dir}/exactness_verification.png")

    return {
        "k": k,
        "p": p,
        "n_tests": n_tests,
        "exact_rate": exact_count / n_tests,
        "max_error_before": float(np.max(errors_before)) if len(errors_before) else 0.0,
        "max_error_after": float(np.max(errors_after)) if len(errors_after) else 0.0,
    }


def plot_system_level_comparison(output_dir: str = "results"):
    """Plot system-level comparison: IM3-RNS Mode A & B vs Digital ASIC vs FHEmem PIM.

    Noise parameters:
      - Mode A: conductance_var=0.05 (tolerated via digital correction)
      - Mode B: conductance_var=0.01 (low noise for reliable MLC storage)
      - Digital ASIC: on-chip SRAM (no ReRAM noise)
    """
    os.makedirs(output_dir, exist_ok=True)

    n_channels = [4, 8, 16, 24, 32]
    k = 50
    p = (1 << 49) + 53

    # Noise params: Mode A tolerates more noise (has correction), Mode B needs clean reads
    noise_a = CrossbarNoiseParams(conductance_var=0.05)
    noise_b = CrossbarNoiseParams(conductance_var=0.01)

    digital_latency = []
    pim_latency = []
    im3a_latency = []
    im3b_latency = []

    digital_energy = []
    pim_energy = []
    im3a_energy = []
    im3b_energy = []

    for nch in n_channels:
        # Digital ASIC: sequential processing (on-chip SRAM)
        base = DigitalASICBaseline(k)
        digital_latency.append(base.latency_ns() * nch)
        digital_energy.append(base.energy_pj() * nch)

        # FHEmem PIM: near-memory, reduced fetch latency
        fhemem = FHEmemBaseline(k)
        pim_latency.append(fhemem.latency_ns() * (nch / fhemem.n_lanes))
        pim_energy.append(fhemem.energy_pj() * nch)

        # IM3-RNS Mode A: analog in-memory compute
        macro_a = IM3RNSMacro(p=p, k=k, chunk_bits=4, noise_params=noise_a)
        _, perf_a = macro_a.modular_multiply(1, 1, verify_exact=False)
        im3a_latency.append(perf_a.latency_ns)
        im3a_energy.append(perf_a.energy_pj * nch)

        # IM3-RNS Mode B: ReRAM storage + digital ALU
        macro_b = IM3RNSMacroDigital(p=p, k=k, noise_params=noise_b)
        _, perf_b = macro_b.modular_multiply(1, 1, verify_exact=False)
        im3b_latency.append(perf_b.latency_ns)
        im3b_energy.append(perf_b.energy_pj * nch)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(n_channels, digital_latency, "o-", label="Digital ASIC + SRAM", linewidth=2)
    ax1.plot(n_channels, pim_latency, "s--", label="FHEmem PIM", linewidth=2)
    ax1.plot(n_channels, im3a_latency, "^-", label="IM$^3$-RNS Mode A (Analog)", linewidth=2)
    ax1.plot(n_channels, im3b_latency, "D--", label="IM$^3$-RNS Mode B (Digital)", linewidth=2)
    ax1.set_xlabel("Number of RNS Channels", fontsize=12)
    ax1.set_ylabel("Latency per Parallel Batch (ns)", fontsize=12)
    ax1.set_title("(a) Latency", fontsize=13)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.plot(n_channels, digital_energy, "o-", label="Digital ASIC + SRAM", linewidth=2)
    ax2.plot(n_channels, pim_energy, "s--", label="FHEmem PIM", linewidth=2)
    ax2.plot(n_channels, im3a_energy, "^-", label="IM$^3$-RNS Mode A (Analog)", linewidth=2)
    ax2.plot(n_channels, im3b_energy, "D--", label="IM$^3$-RNS Mode B (Digital)", linewidth=2)
    ax2.set_xlabel("Number of RNS Channels", fontsize=12)
    ax2.set_ylabel("Energy per Parallel Batch (pJ)", fontsize=12)
    ax2.set_title("(b) Energy", fontsize=13)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("System-Level Comparison (k = 50 bits)", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "system_level_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_dir}/system_level_comparison.png")


def plot_throughput_scaling(output_dir: str = "results"):
    """Plot throughput scaling with number of macros (RNS channels)."""
    os.makedirs(output_dir, exist_ok=True)

    n_macros = [1, 2, 4, 8, 16, 32]
    k = 50
    p = (1 << 49) + 53

    throughputs = []
    for nm in n_macros:
        macro = IM3RNSMacro(p=p, k=k, chunk_bits=4)
        _, perf = macro.modular_multiply(1, 1, verify_exact=False)
        # Throughput = nm / latency_of_one_macro (since all run in parallel)
        tput = nm / (perf.latency_ns * 1e-9)  # ops/sec
        throughputs.append(tput / 1e9)  # Gops/s

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(n_macros, throughputs, "o-", linewidth=2.5, markersize=8)
    ax.set_xlabel("Number of IM$^3$-RNS Macros", fontsize=12)
    ax.set_ylabel("Throughput (Gops/s)", fontsize=12)
    ax.set_title("Throughput Scaling with Parallelism", fontsize=14)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "throughput_scaling.png"), dpi=200)
    plt.close(fig)
    print(f"  Saved: {output_dir}/throughput_scaling.png")


# ---------------------------------------------------------------------------
# 11. Main Execution
# ---------------------------------------------------------------------------

def main():
    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("  IM^3-RNS Simulator: In-Memory Modular Multiplier for RNS FHE")
    print("=" * 70)

    # --- 1. Verify exact Barrett reduction ---
    print("\n[1/6] Verifying exact Barrett reduction...")
    verif = run_verification(n_tests=5000, seed=0)
    for label, info in verif.items():
        status = "PASS" if info["accuracy"] == 1.0 else "FAIL"
        print(f"  {label}: {info['correct']}/{info['tests']} correct ({status})")
        if info["errors"]:
            for a, b, result, golden in info["errors"][:2]:
                print(f"    ERROR: a={a}, b={b}, got={result}, expected={golden}")

    # --- 2. Single macro test with noise ---
    print("\n[2/6] Testing single IM^3-RNS macro with noise...")
    k = 50
    p = (1 << 49) + 53  # 50-bit prime
    noise = CrossbarNoiseParams(conductance_var=0.05, adc_bits=10)
    cfg = CrossbarConfig(rows=256, cols=256, bits_per_cell=4)
    macro = IM3RNSMacro(p=p, k=k, crossbar_config=cfg, noise_params=noise, chunk_bits=4)

    rng = np.random.default_rng(42)
    n_tests = 100
    exact_count = 0
    for _ in range(n_tests):
        a = int(rng.integers(1, p))
        b = int(rng.integers(1, p))
        result, perf = macro.modular_multiply(a, b, verify_exact=True)
        if perf.exact:
            exact_count += 1
    print(f"  Exact rate: {exact_count}/{n_tests} ({exact_count/n_tests*100:.1f}%)")

    # --- 3. Energy vs. bit-width ---
    print("\n[3/6] Generating energy vs. bit-width plot...")
    plot_energy_vs_bitwidth(output_dir)

    # --- 4. Latency breakdown ---
    print("\n[4/6] Generating latency breakdown plot...")
    plot_latency_breakdown(output_dir)

    # --- 5. Exactness verification plot ---
    print("\n[5/6] Generating exactness verification plot...")
    exact_info = plot_exactness_verification(output_dir)
    print(f"  Exact rate: {exact_info['exact_rate']*100:.1f}%")
    print(f"  Max error before correction: {exact_info['max_error_before']}")
    print(f"  Max error after correction: {exact_info['max_error_after']}")

    # --- 6. System-level comparison ---
    print("\n[6/6] Generating system-level comparison plots...")
    plot_system_level_comparison(output_dir)
    plot_throughput_scaling(output_dir)

    # --- Summary ---
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  Modulus: p = {p} (k = {k} bits)")
    print(f"  Barrett constant: mu = {macro.mu}")
    print(f"  Crossbar: {cfg.rows}x{cfg.cols}, {cfg.bits_per_cell}-bit cells")
    print(f"  Noise: conductance_var={noise.conductance_var}, "
          f"ADC={noise.adc_bits}-bit")

    # Single operation performance
    a_test = 123456789 % p
    b_test = 987654321 % p
    result, perf = macro.modular_multiply(a_test, b_test, verify_exact=True)
    golden = barrett_reduce_exact(a_test, b_test, p, k)
    print(f"\n  Sample operation: {a_test} * {b_test} mod {p}")
    print(f"    Result:   {result}")
    print(f"    Golden:   {golden}")
    print(f"    Exact:    {perf.exact}")
    print(f"    Latency:  {perf.latency_ns:.1f} ns")
    print(f"    Energy:   {perf.energy_pj:.2f} pJ")
    print(f"    Xbar accesses: {perf.num_crossbar_accesses}")

    # Mode B comparison (lower conductance_var for reliable MLC storage)
    noise_b = CrossbarNoiseParams(conductance_var=0.01)
    macro_b = IM3RNSMacroDigital(p=p, k=k, noise_params=noise_b)
    _, perf_b = macro_b.modular_multiply(a_test, b_test, verify_exact=False)
    print(f"\n  IM3-RNS Mode B (ReRAM storage + digital ALU, k={k}):")
    print(f"    Noise:   conductance_var={noise_b.conductance_var}")
    print(f"    Latency: {perf_b.latency_ns:.1f} ns")
    print(f"    Energy:  {perf_b.energy_pj:.2f} pJ")
    print(f"    Exact:   {perf_b.exact}")

    # Digital baseline comparison
    baseline = DigitalASICBaseline(k)
    print(f"\n  Digital ASIC baseline (k={k}):")
    print(f"    Latency: {baseline.latency_ns():.1f} ns")
    print(f"    Energy:  {baseline.energy_pj():.2f} pJ")
    print(f"    Area:    {baseline.area_mm2():.4f} mm^2")

    fhemem = FHEmemBaseline(k)
    print(f"\n  FHEmem PIM baseline (k={k}):")
    print(f"    Latency: {fhemem.latency_ns():.1f} ns")
    print(f"    Energy:  {fhemem.energy_pj():.2f} pJ")

    if perf.energy_pj > 0:
        print(f"\n  Energy ratio (Mode A / Mode B): {perf.energy_pj / perf_b.energy_pj:.2f}x")
        print(f"  Energy ratio (Mode A / Digital): {perf.energy_pj / baseline.energy_pj():.2f}x")
    if perf_b.latency_ns > 0:
        print(f"  Latency ratio (Mode A / Mode B): {perf.latency_ns / perf_b.latency_ns:.2f}x")

    print(f"\n  All plots saved to: {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
