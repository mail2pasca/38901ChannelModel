"""
Unit tests for TDDFrameConfig and related timing utilities.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ducting_simulator.tdd_frame import (
    TDDFrameConfig,
    NRNumerology,
    SpecialSlotConfig,
    get_slot_timing,
    make_tdd_config_5g_macro,
    make_tdd_config_large_gp,
    make_tdd_config_mu0,
)

C = 2.998e8


class TestSlotTiming:
    def test_mu1_slot_duration_500us(self):
        timing = get_slot_timing(NRNumerology.MU1)
        assert abs(timing.slot_duration_us - 500.0) < 0.1

    def test_mu0_slot_duration_1000us(self):
        timing = get_slot_timing(NRNumerology.MU0)
        assert abs(timing.slot_duration_us - 1000.0) < 0.1

    def test_mu2_slot_duration_250us(self):
        timing = get_slot_timing(NRNumerology.MU2)
        assert abs(timing.slot_duration_us - 250.0) < 0.1

    def test_mu1_slots_per_frame_20(self):
        timing = get_slot_timing(NRNumerology.MU1)
        assert timing.slots_per_frame == 20

    def test_mu0_slots_per_frame_10(self):
        timing = get_slot_timing(NRNumerology.MU0)
        assert timing.slots_per_frame == 10

    def test_symbols_per_slot_always_14(self):
        for mu in NRNumerology:
            timing = get_slot_timing(mu)
            assert timing.symbols_per_slot == 14


class TestSpecialSlotConfig:
    def test_valid_config(self):
        cfg = SpecialSlotConfig(dl_symbols=10, gp_symbols=2, ul_symbols=2)
        assert cfg.gp_symbols == 2

    def test_invalid_total_raises(self):
        with pytest.raises(ValueError):
            SpecialSlotConfig(dl_symbols=10, gp_symbols=3, ul_symbols=3)  # total=16

    def test_min_gp(self):
        # 1 GP symbol, rest to DL
        cfg = SpecialSlotConfig(dl_symbols=11, gp_symbols=1, ul_symbols=2)
        assert cfg.gp_symbols == 1


class TestTDDFrameConfig:
    def setup_method(self):
        self.cfg = make_tdd_config_5g_macro()

    def test_guard_period_symbols(self):
        assert self.cfg.guard_period_symbols == 2

    def test_guard_period_us_positive(self):
        assert self.cfg.guard_period_us > 0

    def test_max_tolerated_range_positive(self):
        assert self.cfg.max_tolerated_range_km > 0

    def test_max_range_increases_with_gp(self):
        cfg_small = make_tdd_config_5g_macro()
        cfg_large = make_tdd_config_large_gp()
        assert cfg_large.max_tolerated_range_km > cfg_small.max_tolerated_range_km

    def test_ul_slot_fraction_positive(self):
        assert 0 < self.cfg.ul_slot_fraction < 1

    def test_noise_power_dbm_negative(self):
        noise = self.cfg.noise_power_dbm()
        assert noise < 0, "Noise power should be well below 0 dBm"

    def test_noise_power_scales_with_bw(self):
        cfg_narrow = TDDFrameConfig(
            mu=NRNumerology.MU1, pattern="DDDSU",
            special_slot=SpecialSlotConfig(10, 2, 2),
            bandwidth_mhz=10.0,
        )
        cfg_wide = TDDFrameConfig(
            mu=NRNumerology.MU1, pattern="DDDSU",
            special_slot=SpecialSlotConfig(10, 2, 2),
            bandwidth_mhz=100.0,
        )
        # 100 MHz vs 10 MHz → 10 dB difference
        diff = cfg_wide.noise_power_dbm() - cfg_narrow.noise_power_dbm()
        assert abs(diff - 10.0) < 0.5

    def test_invalid_pattern_raises(self):
        with pytest.raises(ValueError):
            TDDFrameConfig(
                mu=NRNumerology.MU1,
                pattern="DDDFX",  # invalid chars
                special_slot=SpecialSlotConfig(10, 2, 2),
            )

    def test_pattern_without_special_raises(self):
        with pytest.raises(ValueError):
            TDDFrameConfig(
                mu=NRNumerology.MU1,
                pattern="DDDDU",  # no S
                special_slot=SpecialSlotConfig(10, 2, 2),
            )


class TestTimingOffsetAnalysis:
    def setup_method(self):
        self.cfg = make_tdd_config_5g_macro()
        self.max_range = self.cfg.max_tolerated_range_km

    def test_within_gp_no_interference(self):
        # Distance well within GP limit
        d = self.max_range * 0.5
        result = self.cfg.timing_offset_analysis(d)
        assert not result["gp_exceeded"]
        assert result["interfered_ul_symbols"] == 0
        assert result["interference_fraction"] == 0.0

    def test_beyond_gp_causes_interference(self):
        # Distance 5× beyond GP limit
        d = self.max_range * 5.0
        result = self.cfg.timing_offset_analysis(d)
        assert result["gp_exceeded"]
        assert result["interfered_ul_symbols"] > 0
        assert result["interference_fraction"] > 0.0

    def test_interference_fraction_capped_at_1(self):
        # Very long distance – cannot exceed 100% of UL symbols
        result = self.cfg.timing_offset_analysis(5000.0)
        assert result["interference_fraction"] <= 1.0

    def test_propagation_delay_correct(self):
        d_km = 300.0
        result = self.cfg.timing_offset_analysis(d_km)
        expected_us = d_km * 1e3 / C * 1e6
        assert abs(result["propagation_delay_us"] - expected_us) < 0.1

    def test_mu0_longer_gp_than_mu1(self):
        """μ=0 has longer symbol duration → longer GP per symbol."""
        cfg_mu0 = make_tdd_config_mu0()
        cfg_mu1 = make_tdd_config_5g_macro()
        assert cfg_mu0.guard_period_us > cfg_mu1.guard_period_us
