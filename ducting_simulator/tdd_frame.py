"""
5G NR TDD Frame Structure and Timing Model

Models the TDD slot/symbol structure defined in 3GPP TS 38.211 and
the Guard Period (GP) timing that determines how much propagation delay
the system can tolerate before remote interference occurs.

Numerology (μ):
    μ=0  SCS=15 kHz   Slot=1.0 ms   Symbol=71.4 µs  GP(20sym)=1428 µs → 214 km
    μ=1  SCS=30 kHz   Slot=0.5 ms   Symbol=35.7 µs  GP(20sym)= 714 µs → 107 km
    μ=2  SCS=60 kHz   Slot=0.25 ms  Symbol=17.9 µs  GP(20sym)= 357 µs →  54 km
    μ=3  SCS=120 kHz  Slot=0.125 ms Symbol= 8.9 µs  GP(20sym)= 179 µs →  27 km

Guard Period:
    The GP is configured as a number of symbols in a "special slot" S.
    It must satisfy:  GP_duration ≥ 2 × propagation_delay + T_switch
    where T_switch is the Tx/Rx switching time (typically ~20 µs for macro).

    Maximum tolerated one-way distance:
        d_max = c × (GP_duration - T_switch) / 2

    Any aggressor BS farther than d_max but reachable via ducting causes
    its DL signal to land in the victim's UL symbols → remote interference.

TDD Pattern:
    Slots are labelled: D (downlink), U (uplink), S (special with GP).
    A common 5G NR pattern is  D D D D D D D S U U  (10-slot period for μ=1).
    The fraction of UL slots determines maximum DL/UL capacity ratio.

References:
    3GPP TS 38.211 §4.3, Table 4.3.2-1
    3GPP TR 38.866 §5.1 (Remote Interference Management)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import List, Tuple

import numpy as np

# Speed of light (m/s)
C = 2.998e8


class NRNumerology(IntEnum):
    """5G NR subcarrier spacing configurations (μ)."""
    MU0 = 0   # 15 kHz SCS
    MU1 = 1   # 30 kHz SCS  ← most common for sub-6 GHz macro
    MU2 = 2   # 60 kHz SCS
    MU3 = 3   # 120 kHz SCS (mmWave)


@dataclass(frozen=True)
class SlotTiming:
    """Pre-computed timing parameters for a given numerology."""
    mu: int
    scs_khz: float          # Subcarrier spacing (kHz)
    slot_duration_us: float # One slot duration (µs)
    symbol_duration_us: float  # One OFDM symbol including CP (µs)
    symbols_per_slot: int   # Always 14 (normal CP)
    frame_duration_ms: float   # 10 ms always
    slots_per_frame: int


def get_slot_timing(mu: NRNumerology) -> SlotTiming:
    """Return slot timing for a given numerology."""
    scs_khz = 15.0 * (2 ** int(mu))
    slot_duration_us = 1000.0 / (2 ** int(mu))   # 1 ms / 2^μ  → µs
    symbol_duration_us = slot_duration_us / 14.0
    slots_per_frame = int(10.0 * (2 ** int(mu)))  # 10 × 2^μ slots per 10 ms frame
    return SlotTiming(
        mu=int(mu),
        scs_khz=scs_khz,
        slot_duration_us=slot_duration_us,
        symbol_duration_us=symbol_duration_us,
        symbols_per_slot=14,
        frame_duration_ms=10.0,
        slots_per_frame=slots_per_frame,
    )


class SlotType:
    """Labels for TDD slot types."""
    DOWNLINK = "D"
    UPLINK = "U"
    SPECIAL = "S"  # Contains DL symbols + GP + UL symbols


@dataclass
class SpecialSlotConfig:
    """
    Division of the special slot (14 symbols total).

    dl_symbols + gp_symbols + ul_symbols = 14
    """
    dl_symbols: int = 10    # DL PDSCH symbols
    gp_symbols: int = 2     # Guard Period symbols  ← key for remote interference
    ul_symbols: int = 2     # UL PUCCH/SRS symbols

    def __post_init__(self) -> None:
        total = self.dl_symbols + self.gp_symbols + self.ul_symbols
        if total != 14:
            raise ValueError(
                f"dl+gp+ul must equal 14 symbols, got {total}."
            )


@dataclass
class TDDFrameConfig:
    """
    Complete TDD frame configuration.

    Parameters:
        mu:             5G NR numerology (0–3).
        pattern:        Sequence of 'D', 'U', 'S' per slot in one period.
                        e.g., "DDDSU" for a 5-slot period.
        special_slot:   Symbol allocation within the special slot.
        tx_rx_switch_us: Tx/Rx hardware switching time (µs). Typically 10–30 µs.
        bandwidth_mhz:  Channel bandwidth (MHz).
        noise_figure_db: BS receiver noise figure (dB).
    """

    mu: NRNumerology = NRNumerology.MU1
    pattern: str = "DDDSU"
    special_slot: SpecialSlotConfig = None  # type: ignore[assignment]
    tx_rx_switch_us: float = 20.0
    bandwidth_mhz: float = 100.0
    noise_figure_db: float = 7.0

    def __post_init__(self) -> None:
        if self.special_slot is None:
            self.special_slot = SpecialSlotConfig()
        valid_chars = set("DUS")
        if not all(c in valid_chars for c in self.pattern.upper()):
            raise ValueError("pattern must contain only 'D', 'U', 'S'.")
        self.pattern = self.pattern.upper()
        if "S" not in self.pattern:
            raise ValueError("TDD pattern must contain at least one 'S' (special) slot.")
        self._timing = get_slot_timing(self.mu)

    # ------------------------------------------------------------------
    # Timing properties
    # ------------------------------------------------------------------

    @property
    def timing(self) -> SlotTiming:
        return self._timing

    @property
    def guard_period_symbols(self) -> int:
        return self.special_slot.gp_symbols

    @property
    def guard_period_us(self) -> float:
        """Total GP duration in microseconds."""
        return self.special_slot.gp_symbols * self._timing.symbol_duration_us

    @property
    def guard_period_s(self) -> float:
        return self.guard_period_us * 1e-6

    @property
    def max_tolerated_range_km(self) -> float:
        """
        Maximum BS-to-BS distance whose round-trip delay fits in the GP,
        leaving room for the Tx/Rx switch time.

            d_max = c × (GP - T_switch) / 2
        """
        usable_gp_s = max(0.0, self.guard_period_s - self.tx_rx_switch_us * 1e-6)
        return (C * usable_gp_s / 2.0) / 1e3  # km

    @property
    def slot_duration_us(self) -> float:
        return self._timing.slot_duration_us

    @property
    def symbol_duration_us(self) -> float:
        return self._timing.symbol_duration_us

    # ------------------------------------------------------------------
    # Frame composition
    # ------------------------------------------------------------------

    @property
    def ul_slot_fraction(self) -> float:
        """Fraction of slots that are pure UL."""
        return self.pattern.count("U") / len(self.pattern)

    @property
    def dl_slot_fraction(self) -> float:
        """Fraction of slots that are pure DL."""
        return self.pattern.count("D") / len(self.pattern)

    @property
    def ul_symbol_capacity(self) -> int:
        """
        Total UL symbols per pattern period (including special slot UL symbols).
        Used to compute the 'clean' UL capacity before interference.
        """
        ul_full = self.pattern.count("U") * self._timing.symbols_per_slot
        ul_special = self.pattern.count("S") * self.special_slot.ul_symbols
        return ul_full + ul_special

    @property
    def total_symbols_per_period(self) -> int:
        return len(self.pattern) * self._timing.symbols_per_slot

    # ------------------------------------------------------------------
    # Remote interference timing analysis
    # ------------------------------------------------------------------

    def timing_offset_analysis(self, aggressor_distance_km: float) -> dict:
        """
        Analyse the timing relationship between the aggressor BS's DL
        transmission and the victim BS's UL receive window.

        The aggressor's DL arrives at the victim with a one-way delay τ.
        If τ > GP_duration, the aggressor's DL overlaps the victim's UL.

        Returns a dict with:
            propagation_delay_us : one-way delay (µs)
            exceeds_gp           : True if delay > GP
            timing_advance_violation_us : how much the delay exceeds the GP (µs)
            interfered_ul_symbols: estimated number of UL symbols affected per pattern
            interference_fraction: fraction of UL symbols affected (0–1)
        """
        delay_us = (aggressor_distance_km * 1e3 / C) * 1e6  # µs
        gp_exceeded = delay_us > self.guard_period_us

        if not gp_exceeded:
            return {
                "propagation_delay_us": delay_us,
                "gp_exceeded": False,
                "timing_advance_violation_us": 0.0,
                "interfered_ul_symbols": 0,
                "interference_fraction": 0.0,
            }

        # How far the delay spills into UL territory (µs)
        violation_us = delay_us - self.guard_period_us

        # Each fully corrupted UL symbol adds full interference.
        # Fractional symbol is partially corrupted.
        sym_dur = self._timing.symbol_duration_us
        symbols_fully_corrupted = int(violation_us / sym_dur)

        # The corruption "wraps" across multiple UL slots if violation > 1 slot.
        # Cap at total available UL symbols per period.
        total_ul = self.ul_symbol_capacity
        interfered = min(symbols_fully_corrupted + 1, total_ul)

        return {
            "propagation_delay_us": delay_us,
            "gp_exceeded": True,
            "timing_advance_violation_us": violation_us,
            "interfered_ul_symbols": interfered,
            "interference_fraction": interfered / max(total_ul, 1),
        }

    def noise_power_dbm(self) -> float:
        """
        Thermal noise power at receiver (dBm).

        N = kTB + NF
        where B = bandwidth, NF = noise figure.
        """
        k_boltzmann = 1.380649e-23  # J/K
        temp_k = 290.0              # Standard temperature (K)
        bw_hz = self.bandwidth_mhz * 1e6
        noise_w = k_boltzmann * temp_k * bw_hz
        noise_dbm = 10.0 * np.log10(noise_w / 1e-3)
        return noise_dbm + self.noise_figure_db

    def summary(self) -> str:
        """Human-readable configuration summary."""
        t = self._timing
        lines = [
            f"TDD Frame Configuration",
            f"  Numerology       : μ={self.mu} (SCS={t.scs_khz:.0f} kHz)",
            f"  Pattern          : {self.pattern}  (period={len(self.pattern)} slots)",
            f"  Slot duration    : {t.slot_duration_us:.1f} µs",
            f"  Symbol duration  : {t.symbol_duration_us:.2f} µs",
            f"  Special slot     : {self.special_slot.dl_symbols}D + "
            f"{self.special_slot.gp_symbols}GP + {self.special_slot.ul_symbols}U",
            f"  Guard Period     : {self.guard_period_us:.2f} µs  "
            f"({self.guard_period_symbols} symbols)",
            f"  Max safe range   : {self.max_tolerated_range_km:.1f} km",
            f"  UL slot fraction : {self.ul_slot_fraction:.1%}",
            f"  Noise power      : {self.noise_power_dbm():.1f} dBm",
            f"  Bandwidth        : {self.bandwidth_mhz:.0f} MHz",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Common TDD configurations
# ---------------------------------------------------------------------------

def make_tdd_config_5g_macro() -> TDDFrameConfig:
    """
    Typical 5G NR macro deployment.
    μ=1, 100 MHz BW, 'DDDSU' 5-slot period, GP=2 symbols.
    """
    return TDDFrameConfig(
        mu=NRNumerology.MU1,
        pattern="DDDSU",
        special_slot=SpecialSlotConfig(dl_symbols=10, gp_symbols=2, ul_symbols=2),
        tx_rx_switch_us=20.0,
        bandwidth_mhz=100.0,
        noise_figure_db=7.0,
    )


def make_tdd_config_large_gp() -> TDDFrameConfig:
    """
    Extended guard period config to handle larger cells.
    GP=6 symbols → max range ~64 km.
    """
    return TDDFrameConfig(
        mu=NRNumerology.MU1,
        pattern="DDDSU",
        special_slot=SpecialSlotConfig(dl_symbols=6, gp_symbols=6, ul_symbols=2),
        tx_rx_switch_us=20.0,
        bandwidth_mhz=100.0,
        noise_figure_db=7.0,
    )


def make_tdd_config_mu0() -> TDDFrameConfig:
    """
    μ=0 (15 kHz SCS) with larger symbols → longer GP per symbol.
    Pattern 'DDDSU', GP=2 symbols → max range ~43 km.
    """
    return TDDFrameConfig(
        mu=NRNumerology.MU0,
        pattern="DDDSU",
        special_slot=SpecialSlotConfig(dl_symbols=10, gp_symbols=2, ul_symbols=2),
        tx_rx_switch_us=20.0,
        bandwidth_mhz=20.0,
        noise_figure_db=7.0,
    )
