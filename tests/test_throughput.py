"""
Unit tests for ThroughputEngine.
"""

import pytest
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ducting_simulator.throughput import ThroughputEngine, MCS_SINR_THRESHOLD, MCS_SE
from ducting_simulator.interference import InterferenceResult


def make_interference_result(
    sinr_clean_db: float,
    sinr_effective_db: float,
    interference_fraction: float,
    distance_km: float = 300.0,
    gp_exceeded: bool = True,
) -> InterferenceResult:
    """Helper to build a minimal InterferenceResult for testing."""
    return InterferenceResult(
        distance_km=distance_km,
        propagation_delay_us=distance_km / 2.998e5,
        gp_exceeded=gp_exceeded,
        pl_normal_db=160.0,
        pl_ducting_db=130.0,
        ducting_gain_db=30.0,
        interference_power_dbm=-85.0,
        noise_power_dbm=-95.0,
        sinr_no_interference_db=sinr_clean_db,
        sinr_with_interference_db=sinr_effective_db - 5.0,
        effective_sinr_db=sinr_effective_db,
        interference_fraction=interference_fraction,
    )


class TestMCSSelection:
    def test_high_sinr_selects_high_mcs(self):
        engine = ThroughputEngine(bandwidth_mhz=100.0, ul_symbol_fraction=0.2)
        mcs, se = engine._sinr_to_mcs(35.0)
        assert mcs >= 25, f"Expected high MCS, got {mcs}"

    def test_low_sinr_selects_low_mcs(self):
        engine = ThroughputEngine(bandwidth_mhz=100.0, ul_symbol_fraction=0.2)
        mcs, se = engine._sinr_to_mcs(-5.0)
        assert mcs <= 3, f"Expected low MCS, got {mcs}"

    def test_mcs_increases_with_sinr(self):
        engine = ThroughputEngine(bandwidth_mhz=100.0, ul_symbol_fraction=0.2)
        mcs_low, _ = engine._sinr_to_mcs(5.0)
        mcs_high, _ = engine._sinr_to_mcs(25.0)
        assert mcs_high >= mcs_low

    def test_se_increases_with_sinr(self):
        engine = ThroughputEngine(bandwidth_mhz=100.0, ul_symbol_fraction=0.2)
        _, se_low = engine._sinr_to_mcs(0.0)
        _, se_high = engine._sinr_to_mcs(30.0)
        assert se_high > se_low


class TestThroughputComputation:
    def setup_method(self):
        self.engine = ThroughputEngine(
            bandwidth_mhz=100.0,
            ul_symbol_fraction=0.2,
            bler_target=0.10,
            overhead_factor=0.85,
        )

    def test_no_interference_no_degradation(self):
        """When interference_fraction=0, clean and degraded TP should be equal."""
        result = make_interference_result(
            sinr_clean_db=20.0,
            sinr_effective_db=20.0,
            interference_fraction=0.0,
            gp_exceeded=False,
        )
        tp = self.engine.compute(result)
        assert tp.throughput_degradation_pct < 1.0  # <1% degradation

    def test_full_interference_degrades_throughput(self):
        """100% UL symbol interference with much lower SINR should degrade TP."""
        result = make_interference_result(
            sinr_clean_db=20.0,
            sinr_effective_db=0.0,  # severe degradation
            interference_fraction=1.0,
        )
        tp = self.engine.compute(result)
        assert tp.throughput_degradation_pct > 50.0, (
            f"Expected >50% degradation, got {tp.throughput_degradation_pct:.1f}%"
        )

    def test_throughput_positive(self):
        result = make_interference_result(
            sinr_clean_db=15.0, sinr_effective_db=10.0, interference_fraction=0.5
        )
        tp = self.engine.compute(result)
        assert tp.throughput_clean_mbps > 0
        assert tp.throughput_degraded_mbps >= 0

    def test_degraded_tp_leq_clean_tp(self):
        result = make_interference_result(
            sinr_clean_db=20.0, sinr_effective_db=10.0, interference_fraction=0.5
        )
        tp = self.engine.compute(result)
        assert tp.throughput_degraded_mbps <= tp.throughput_clean_mbps

    def test_throughput_scales_with_bandwidth(self):
        result = make_interference_result(
            sinr_clean_db=15.0, sinr_effective_db=10.0, interference_fraction=0.0
        )
        engine_100 = ThroughputEngine(bandwidth_mhz=100.0, ul_symbol_fraction=0.2)
        engine_200 = ThroughputEngine(bandwidth_mhz=200.0, ul_symbol_fraction=0.2)
        tp_100 = engine_100.compute(result)
        tp_200 = engine_200.compute(result)
        ratio = tp_200.throughput_clean_mbps / tp_100.throughput_clean_mbps
        assert abs(ratio - 2.0) < 0.05, f"Expected 2× throughput, got {ratio:.2f}×"

    def test_shannon_capacity_upper_bounds_mcs_throughput(self):
        """Shannon capacity should always exceed practical MCS-based throughput."""
        result = make_interference_result(
            sinr_clean_db=20.0, sinr_effective_db=15.0, interference_fraction=0.3
        )
        tp = self.engine.compute(result)
        # Shannon doesn't include BLER penalty / overhead, so it should be higher
        assert tp.shannon_clean_mbps >= tp.throughput_clean_mbps

    def test_degradation_pct_in_range(self):
        result = make_interference_result(
            sinr_clean_db=20.0, sinr_effective_db=5.0, interference_fraction=0.8
        )
        tp = self.engine.compute(result)
        assert 0.0 <= tp.throughput_degradation_pct <= 100.0

    def test_batch_compute(self):
        results = [
            make_interference_result(20.0, 15.0, 0.2, distance_km=100.0 * (i + 1))
            for i in range(5)
        ]
        tp_list = self.engine.compute_from_list(results)
        assert len(tp_list) == 5

    def test_extract_arrays(self):
        results = [
            make_interference_result(20.0, 15.0 - i, 0.1 * i, distance_km=100.0 * (i + 1))
            for i in range(5)
        ]
        tp_list = self.engine.compute_from_list(results)
        arrays = ThroughputEngine.extract_arrays(tp_list)
        assert "throughput_degradation_pct" in arrays
        assert len(arrays["throughput_degradation_pct"]) == 5
