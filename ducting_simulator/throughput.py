"""
Throughput Degradation Engine

Maps SINR values to spectral efficiency and actual throughput using
the 5G NR MCS (Modulation and Coding Scheme) table from 3GPP TS 38.214,
then computes throughput degradation caused by ducting interference.

MCS Table (3GPP TS 38.214 Table 5.1.3.1-2, 64-QAM table):
    Each MCS index maps to a modulation order (Qm) and code rate (R).
    Spectral efficiency (SE) = Qm × R  [bits/symbol].

Shannon Capacity (upper bound):
    C = BW × log2(1 + SINR)  [bps]

Practical throughput (via MCS table):
    1. Find highest MCS index where SINR ≥ SINR_threshold(MCS).
    2. Compute throughput = SE × BW × (UL_symbol_fraction) × (1 - BLER_target).

The BLER target is set to 10% (standard 3GPP target for initial transmission).

Throughput Degradation:
    ΔT = (T_clean - T_degraded) / T_clean × 100%

    where T_clean is throughput without ducting interference,
          T_degraded is throughput with ducting interference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .interference import InterferenceResult


# ---------------------------------------------------------------------------
# MCS Table – 3GPP TS 38.214 Table 5.1.3.1-2 (64-QAM)
# (MCS index, modulation order Qm, target code rate R×1024, SINR threshold dB)
# SINR thresholds derived from AWGN link-level curves with 10% BLER target.
# ---------------------------------------------------------------------------

MCS_TABLE_64QAM = [
    # (mcs_index, Qm, R_x1024, SE_bits_per_symbol, SINR_threshold_dB)
    (0,  2, 120,  0.2344, -6.7),
    (1,  2, 157,  0.3066, -4.7),
    (2,  2, 193,  0.3770, -2.3),
    (3,  2, 251,  0.4902, -0.5),
    (4,  2, 308,  0.6016,  1.0),
    (5,  2, 379,  0.7402,  2.7),
    (6,  2, 449,  0.8770,  4.2),
    (7,  2, 526,  1.0273,  5.9),
    (8,  2, 602,  1.1758,  7.7),
    (9,  2, 679,  1.3262,  9.0),
    (10, 4, 340,  1.3281, 10.2),
    (11, 4, 378,  1.4766, 11.1),
    (12, 4, 434,  1.6953, 12.5),
    (13, 4, 490,  1.9141, 13.9),
    (14, 4, 553,  2.1602, 15.3),
    (15, 4, 616,  2.4063, 16.8),
    (16, 4, 658,  2.5703, 18.0),
    (17, 6, 438,  2.5664, 19.1),
    (18, 6, 466,  2.7305, 20.2),
    (19, 6, 517,  3.0293, 21.0),
    (20, 6, 567,  3.3223, 22.0),
    (21, 6, 616,  3.6094, 23.2),
    (22, 6, 666,  3.9023, 24.4),
    (23, 6, 719,  4.2129, 25.7),
    (24, 6, 772,  4.5234, 27.0),
    (25, 6, 822,  4.8164, 28.2),
    (26, 6, 873,  5.1152, 29.5),
    (27, 6, 910,  5.3320, 30.5),
    (28, 6, 948,  5.5547, 31.5),
]

MCS_INDICES = np.array([r[0] for r in MCS_TABLE_64QAM])
MCS_QM = np.array([r[1] for r in MCS_TABLE_64QAM])
MCS_SE = np.array([r[3] for r in MCS_TABLE_64QAM])  # bits/symbol
MCS_SINR_THRESHOLD = np.array([r[4] for r in MCS_TABLE_64QAM])  # dB


@dataclass
class ThroughputResult:
    """
    Throughput computed for one scenario.

    Attributes:
        sinr_clean_db:          SINR without interference (dB).
        sinr_effective_db:      SINR accounting for interfered UL symbols (dB).
        mcs_clean:              MCS index selected without interference.
        mcs_degraded:           MCS index selected with effective SINR.
        se_clean_bps_hz:        Spectral efficiency without interference (bps/Hz).
        se_degraded_bps_hz:     Spectral efficiency with interference (bps/Hz).
        throughput_clean_mbps:  UL throughput without interference (Mbps).
        throughput_degraded_mbps: UL throughput with interference (Mbps).
        throughput_degradation_pct: Degradation (%).
        shannon_clean_mbps:     Shannon capacity without interference (Mbps).
        shannon_degraded_mbps:  Shannon capacity with interference (Mbps).
    """
    sinr_clean_db: float
    sinr_effective_db: float
    mcs_clean: int
    mcs_degraded: int
    se_clean_bps_hz: float
    se_degraded_bps_hz: float
    throughput_clean_mbps: float
    throughput_degraded_mbps: float
    throughput_degradation_pct: float
    shannon_clean_mbps: float
    shannon_degraded_mbps: float
    distance_km: float = 0.0
    interference_fraction: float = 0.0

    def __str__(self) -> str:
        return (
            f"  SINR (clean/eff) : {self.sinr_clean_db:.1f} / {self.sinr_effective_db:.1f} dB\n"
            f"  MCS (clean/deg)  : {self.mcs_clean} / {self.mcs_degraded}\n"
            f"  SE (clean/deg)   : {self.se_clean_bps_hz:.3f} / {self.se_degraded_bps_hz:.3f} bps/Hz\n"
            f"  Throughput clean : {self.throughput_clean_mbps:.2f} Mbps\n"
            f"  Throughput deg.  : {self.throughput_degraded_mbps:.2f} Mbps\n"
            f"  Degradation      : {self.throughput_degradation_pct:.1f} %\n"
            f"  Shannon (cl/deg) : {self.shannon_clean_mbps:.2f} / {self.shannon_degraded_mbps:.2f} Mbps\n"
        )


class ThroughputEngine:
    """
    Converts interference simulation results into UL throughput figures
    and computes percentage throughput degradation due to ducting.

    Parameters:
        bandwidth_mhz:      Channel bandwidth for capacity calculation (MHz).
        ul_symbol_fraction: Fraction of time used for UL (from TDD pattern).
        bler_target:        Target block error rate (default 0.10 = 10%).
        overhead_factor:    Reference signal / control overhead factor (0–1).
                            Typical 5G NR: 0.85 (85% usable for data).
    """

    def __init__(
        self,
        bandwidth_mhz: float = 100.0,
        ul_symbol_fraction: float = 0.2,
        bler_target: float = 0.10,
        overhead_factor: float = 0.85,
    ) -> None:
        self.bandwidth_mhz = bandwidth_mhz
        self.ul_symbol_fraction = ul_symbol_fraction
        self.bler_target = bler_target
        self.overhead_factor = overhead_factor

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def compute(self, result: InterferenceResult) -> ThroughputResult:
        """Compute throughput from a single InterferenceResult."""
        sinr_clean = result.sinr_no_interference_db
        sinr_eff = result.effective_sinr_db

        mcs_clean, se_clean = self._sinr_to_mcs(sinr_clean)
        mcs_deg, se_deg = self._sinr_to_mcs(sinr_eff)

        tp_clean = self._se_to_throughput_mbps(se_clean)
        tp_deg = self._se_to_throughput_mbps(se_deg)
        degradation_pct = self._degradation_pct(tp_clean, tp_deg)

        sh_clean = self._shannon_capacity_mbps(sinr_clean)
        sh_deg = self._shannon_capacity_mbps(sinr_eff)

        return ThroughputResult(
            sinr_clean_db=sinr_clean,
            sinr_effective_db=sinr_eff,
            mcs_clean=mcs_clean,
            mcs_degraded=mcs_deg,
            se_clean_bps_hz=se_clean,
            se_degraded_bps_hz=se_deg,
            throughput_clean_mbps=tp_clean,
            throughput_degraded_mbps=tp_deg,
            throughput_degradation_pct=degradation_pct,
            shannon_clean_mbps=sh_clean,
            shannon_degraded_mbps=sh_deg,
            distance_km=result.distance_km,
            interference_fraction=result.interference_fraction,
        )

    def compute_from_list(
        self, results: List[InterferenceResult]
    ) -> List[ThroughputResult]:
        """Batch compute throughput from a list of InterferenceResults."""
        return [self.compute(r) for r in results]

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _sinr_to_mcs(sinr_db: float) -> Tuple[int, float]:
        """
        Select the highest MCS index whose SINR threshold ≤ sinr_db.
        Returns (mcs_index, spectral_efficiency_bps_hz).
        """
        # Find all feasible MCS entries
        feasible = np.where(MCS_SINR_THRESHOLD <= sinr_db)[0]
        if len(feasible) == 0:
            # Below minimum threshold: use MCS 0 but with very low SE
            return 0, max(0.0, MCS_SE[0] * 10.0 ** ((sinr_db - MCS_SINR_THRESHOLD[0]) / 10.0))
        best_idx = feasible[-1]
        return int(MCS_INDICES[best_idx]), float(MCS_SE[best_idx])

    def _se_to_throughput_mbps(self, se_bps_hz: float) -> float:
        """
        Convert spectral efficiency to actual UL throughput (Mbps).

        Throughput = SE × BW × UL_fraction × overhead × (1 - BLER)
        """
        bw_hz = self.bandwidth_mhz * 1e6
        tp = se_bps_hz * bw_hz * self.ul_symbol_fraction * self.overhead_factor * (1.0 - self.bler_target)
        return tp / 1e6  # Convert to Mbps

    def _shannon_capacity_mbps(self, sinr_db: float) -> float:
        """Shannon capacity including BW and UL fraction (Mbps)."""
        sinr_lin = 10.0 ** (sinr_db / 10.0)
        bw_hz = self.bandwidth_mhz * 1e6
        cap = bw_hz * np.log2(1.0 + sinr_lin) * self.ul_symbol_fraction
        return cap / 1e6

    @staticmethod
    def _degradation_pct(tp_clean: float, tp_degraded: float) -> float:
        if tp_clean <= 0:
            return 0.0
        return max(0.0, (tp_clean - tp_degraded) / tp_clean * 100.0)

    # ------------------------------------------------------------------
    # Array extraction for plotting
    # ------------------------------------------------------------------

    @staticmethod
    def extract_arrays(tp_results: List[ThroughputResult]) -> dict:
        """Extract numpy arrays from a list of ThroughputResults."""
        return {
            "distance_km": np.array([r.distance_km for r in tp_results]),
            "sinr_clean_db": np.array([r.sinr_clean_db for r in tp_results]),
            "sinr_effective_db": np.array([r.sinr_effective_db for r in tp_results]),
            "mcs_clean": np.array([r.mcs_clean for r in tp_results]),
            "mcs_degraded": np.array([r.mcs_degraded for r in tp_results]),
            "throughput_clean_mbps": np.array([r.throughput_clean_mbps for r in tp_results]),
            "throughput_degraded_mbps": np.array([r.throughput_degraded_mbps for r in tp_results]),
            "throughput_degradation_pct": np.array([r.throughput_degradation_pct for r in tp_results]),
            "shannon_clean_mbps": np.array([r.shannon_clean_mbps for r in tp_results]),
            "shannon_degraded_mbps": np.array([r.shannon_degraded_mbps for r in tp_results]),
            "interference_fraction": np.array([r.interference_fraction for r in tp_results]),
        }
