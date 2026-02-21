"""
Atmospheric Ducting Channel Model

Models anomalous radio propagation caused by atmospheric ducting.
Under normal conditions, the effective Earth-radius factor k ≈ 4/3.
Ducting traps energy in a low-altitude waveguide, dramatically reducing
path loss at long distances compared to free-space predictions.

Duct types (ITU-R P.834 / P.452 / P.453):
    - Surface duct:     Formed when a temperature inversion occurs near ground.
                        Signals up to ~2–3 GHz can be trapped. Range 100–600 km.
    - Elevated duct:    Inversion layer above the ground. Affects higher frequencies.
                        Range 200–1500 km.
    - Evaporation duct: Over sea surfaces, humidity gradient forms a duct.
                        Range 50–300 km, most relevant for marine paths.

Path Loss Model:
    Normal:   PL_norm(d) = FSPL(d) + α_clutter          [free-space dominated]
    Ducting:  PL_duct(d) = PL_duct_ref + β·log10(d/d_ref) + ζ·d  [waveguide-like]

    where:
        β ≈ 6–10 dB/decade  (vs 20 dB/decade in free space)
        ζ  = residual absorption coefficient (dB/km)
        d_ref = 1 km reference distance

References:
    ITU-R P.452-17, ITU-R P.834-9, Lavergnat & Golé (1998)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Tuple

import numpy as np


# Speed of light (m/s)
C = 2.998e8


class DuctType(Enum):
    """Categories of atmospheric duct."""
    NONE = auto()         # Normal propagation, no duct
    SURFACE = auto()      # Surface duct (temperature inversion near ground)
    ELEVATED = auto()     # Elevated duct (inversion layer aloft)
    EVAPORATION = auto()  # Evaporation duct (sea/coastal, humidity gradient)


@dataclass
class DuctParameters:
    """Physical parameters describing a particular duct."""
    duct_type: DuctType
    duct_height_m: float        # Duct layer height above ground (m)
    delta_N: float              # Refractivity gradient (N-units/km), negative = duct
    occurrence_probability: float  # Probability this duct is present (0–1)
    path_loss_slope_db_dec: float  # dB per decade of distance (β)
    absorption_db_per_km: float    # Residual absorption coefficient (ζ)
    reference_path_loss_db: float  # PL at 1 km reference distance (dB)
    max_range_km: float           # Maximum effective ducting range (km)
    description: str = ""

    def __post_init__(self) -> None:
        if not (0.0 <= self.occurrence_probability <= 1.0):
            raise ValueError("occurrence_probability must be in [0, 1].")
        if self.duct_height_m < 0:
            raise ValueError("duct_height_m must be non-negative.")


# Predefined duct parameter sets keyed by DuctType
# Derived from ITU-R P.452 typical values at 3.5 GHz
DUCT_PRESETS: dict[DuctType, DuctParameters] = {
    DuctType.NONE: DuctParameters(
        duct_type=DuctType.NONE,
        duct_height_m=0.0,
        delta_N=0.0,
        occurrence_probability=0.0,
        path_loss_slope_db_dec=20.0,   # Free-space: 20 dB/decade
        absorption_db_per_km=0.002,    # Minimal clear-air absorption
        reference_path_loss_db=0.0,    # Will be computed from FSPL
        max_range_km=50.0,
        description="Normal propagation (no duct)",
    ),
    DuctType.EVAPORATION: DuctParameters(
        duct_type=DuctType.EVAPORATION,
        duct_height_m=15.0,
        delta_N=-100.0,
        occurrence_probability=0.30,
        path_loss_slope_db_dec=10.0,   # Reduced slope inside duct
        absorption_db_per_km=0.006,
        reference_path_loss_db=0.0,
        max_range_km=400.0,
        description="Evaporation duct (coastal/maritime, 0–400 km)",
    ),
    DuctType.SURFACE: DuctParameters(
        duct_type=DuctType.SURFACE,
        duct_height_m=200.0,
        delta_N=-150.0,
        occurrence_probability=0.10,
        path_loss_slope_db_dec=8.0,    # Strong duct: gentler slope
        absorption_db_per_km=0.004,
        reference_path_loss_db=0.0,
        max_range_km=800.0,
        description="Surface duct (temperature inversion, 100–800 km)",
    ),
    DuctType.ELEVATED: DuctParameters(
        duct_type=DuctType.ELEVATED,
        duct_height_m=1200.0,
        delta_N=-200.0,
        occurrence_probability=0.05,
        path_loss_slope_db_dec=6.0,    # Elevated, very efficient waveguide
        absorption_db_per_km=0.003,
        reference_path_loss_db=0.0,
        max_range_km=1500.0,
        description="Elevated duct (inversion aloft, 200–1500 km)",
    ),
}


class DuctingChannelModel:
    """
    Computes path loss between two base stations under normal and ducting
    propagation conditions.

    Attributes:
        frequency_hz:   Carrier frequency in Hz.
        antenna_height_tx_m: Tx antenna height (m), affects duct coupling.
        antenna_height_rx_m: Rx antenna height (m).
    """

    def __init__(
        self,
        frequency_hz: float = 3.5e9,
        antenna_height_tx_m: float = 30.0,
        antenna_height_rx_m: float = 30.0,
    ) -> None:
        self.frequency_hz = frequency_hz
        self.antenna_height_tx_m = antenna_height_tx_m
        self.antenna_height_rx_m = antenna_height_rx_m
        self._wavelength = C / frequency_hz

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def free_space_path_loss_db(self, distance_km: float) -> float:
        """
        Friis free-space path loss (dB).

        FSPL = 20·log10(4π·d·f / c)
        """
        if distance_km <= 0:
            raise ValueError("distance_km must be positive.")
        d_m = distance_km * 1e3
        fspl = 20.0 * math.log10(4.0 * math.pi * d_m * self.frequency_hz / C)
        return fspl

    def normal_path_loss_db(self, distance_km: float) -> float:
        """
        Path loss under normal (non-ducting) propagation.

        Uses ITU-R P.1411 macro-cell model with 3.5 GHz adjustment.
        PL = 32.45 + 20·log10(f_MHz) + 20·log10(d_km) + α_atm·d
        where α_atm is atmospheric absorption (≈0.002 dB/km at 3.5 GHz).
        """
        if distance_km <= 0:
            raise ValueError("distance_km must be positive.")
        f_mhz = self.frequency_hz / 1e6
        pl = 32.45 + 20.0 * math.log10(f_mhz) + 20.0 * math.log10(distance_km)
        # Atmospheric absorption (oxygen + water vapour, clear sky)
        alpha_atm = 0.002  # dB/km at 3.5 GHz
        pl += alpha_atm * distance_km
        return pl

    def ducting_path_loss_db(
        self,
        distance_km: float,
        duct: DuctParameters,
    ) -> float:
        """
        Path loss under atmospheric ducting conditions.

        Inside the duct, propagation behaves like a leaky waveguide.
        PL_duct(d) = PL_0 + β·log10(d) + ζ·d

        where:
            PL_0  = reference path loss calibrated so PL_duct ≈ PL_norm at
                    the duct onset distance (coupling loss included).
            β     = path loss slope [dB/decade] – much less than 20 for ducts.
            ζ     = residual absorption [dB/km].

        Antenna coupling gain to duct (height penalty):
            If antenna is inside duct height, coupling is efficient (0 dB extra).
            If above duct height, add a coupling loss penalty.
        """
        if distance_km <= 0:
            raise ValueError("distance_km must be positive.")

        if duct.duct_type == DuctType.NONE:
            return self.normal_path_loss_db(distance_km)

        # Reference (onset) distance – duct effect starts at ~10 km
        d_onset_km = 10.0
        pl_onset = self.normal_path_loss_db(d_onset_km)

        # Duct waveguide path loss relative to onset
        if distance_km <= d_onset_km:
            # Below onset: use normal model
            return self.normal_path_loss_db(distance_km)

        pl_duct = (
            pl_onset
            + duct.path_loss_slope_db_dec * math.log10(distance_km / d_onset_km)
            + duct.absorption_db_per_km * (distance_km - d_onset_km)
        )

        # Antenna-to-duct coupling loss:
        #   Antennas above duct height suffer exponential coupling loss.
        coupling_loss_db = self._coupling_loss_db(duct)
        pl_duct += coupling_loss_db

        return pl_duct

    def ducting_gain_db(
        self,
        distance_km: float,
        duct: DuctParameters,
    ) -> float:
        """
        Extra signal gain (dB) at the victim due to ducting vs. normal
        propagation.  Positive value = ducting makes signal STRONGER.
        """
        pl_norm = self.normal_path_loss_db(distance_km)
        pl_duct = self.ducting_path_loss_db(distance_km, duct)
        return pl_norm - pl_duct  # positive when duct reduces PL

    def propagation_delay_s(self, distance_km: float) -> float:
        """One-way propagation delay (seconds)."""
        return (distance_km * 1e3) / C

    def scan_distances(
        self,
        distances_km: np.ndarray,
        duct: DuctParameters,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Vectorised scan over an array of distances.

        Returns:
            pl_normal   : Normal path loss array (dB)
            pl_ducting  : Ducting path loss array (dB)
            ducting_gain: Gain array (dB), positive = stronger received signal
        """
        pl_normal = np.array([self.normal_path_loss_db(d) for d in distances_km])
        pl_ducting = np.array([self.ducting_path_loss_db(d, duct) for d in distances_km])
        ducting_gain = pl_normal - pl_ducting
        return pl_normal, pl_ducting, ducting_gain

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _coupling_loss_db(self, duct: DuctParameters) -> float:
        """
        Penalty (dB) when antenna is above duct height.
        Assumes exponential decay of field above duct lid.
        Scale height ≈ duct_height / 3.
        """
        h_duct = duct.duct_height_m
        if h_duct <= 0:
            return 0.0

        h_tx = self.antenna_height_tx_m
        h_rx = self.antenna_height_rx_m

        def _loss(h_ant: float) -> float:
            if h_ant <= h_duct:
                return 0.0
            scale = max(h_duct / 3.0, 1.0)
            return 0.5 * 20.0 * math.log10(math.e) * (h_ant - h_duct) / scale

        return _loss(h_tx) + _loss(h_rx)


def build_ducting_scenarios() -> dict[str, DuctParameters]:
    """Return a dictionary of named ducting scenarios for simulation sweeps."""
    scenarios = {
        "No Ducting": DUCT_PRESETS[DuctType.NONE],
        "Evaporation Duct": DUCT_PRESETS[DuctType.EVAPORATION],
        "Surface Duct": DUCT_PRESETS[DuctType.SURFACE],
        "Elevated Duct": DUCT_PRESETS[DuctType.ELEVATED],
    }
    return scenarios
