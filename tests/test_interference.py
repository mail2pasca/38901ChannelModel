"""
Unit tests for RemoteInterferenceEngine.
"""

import pytest
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ducting_simulator.interference import (
    RemoteInterferenceEngine,
    AggressorConfig,
    VictimConfig,
)
from ducting_simulator.channel_model import DUCT_PRESETS, DuctType
from ducting_simulator.tdd_frame import make_tdd_config_5g_macro


def make_engine():
    tdd = make_tdd_config_5g_macro()
    victim = VictimConfig(
        rx_gain_dbi=15.0,
        ue_rx_power_dbm=-90.0,
        frequency_hz=3.5e9,
        antenna_height_m=30.0,
    )
    return RemoteInterferenceEngine(tdd, victim)


class TestInterferenceResult:
    def setup_method(self):
        self.engine = make_engine()
        self.tdd = make_tdd_config_5g_macro()

    def _make_aggressor(self, distance_km, duct_type=DuctType.SURFACE):
        return AggressorConfig(
            tx_power_dbm=43.0,
            tx_gain_dbi=15.0,
            distance_km=distance_km,
            duct=DUCT_PRESETS[duct_type],
        )

    def test_result_fields_present(self):
        agg = self._make_aggressor(300.0)
        result = self.engine.compute(agg)
        assert hasattr(result, "distance_km")
        assert hasattr(result, "gp_exceeded")
        assert hasattr(result, "sinr_no_interference_db")
        assert hasattr(result, "effective_sinr_db")
        assert hasattr(result, "interference_fraction")

    def test_no_gp_violation_at_short_range(self):
        """Within GP limit → no interference."""
        max_range = self.tdd.max_tolerated_range_km
        agg = self._make_aggressor(max_range * 0.3)
        result = self.engine.compute(agg)
        assert not result.gp_exceeded
        assert result.interference_fraction == 0.0
        # Effective SINR should equal clean SINR
        assert abs(result.effective_sinr_db - result.sinr_no_interference_db) < 0.1

    def test_gp_violation_at_long_range(self):
        """Beyond GP limit → interference occurs."""
        max_range = self.tdd.max_tolerated_range_km
        agg = self._make_aggressor(max_range * 5.0)
        result = self.engine.compute(agg)
        assert result.gp_exceeded
        assert result.interference_fraction > 0.0
        assert result.sinr_with_interference_db < result.sinr_no_interference_db

    def test_ducting_increases_interference(self):
        """Surface duct should produce more interference than no duct."""
        d = 400.0
        agg_no_duct = self._make_aggressor(d, DuctType.NONE)
        agg_duct = self._make_aggressor(d, DuctType.SURFACE)
        r_no = self.engine.compute(agg_no_duct)
        r_duct = self.engine.compute(agg_duct)
        # Ducting should reduce path loss → higher interference power
        assert r_duct.interference_power_dbm > r_no.interference_power_dbm

    def test_effective_sinr_between_clean_and_degraded(self):
        """Effective SINR must be between clean SINR and worst-case interfered SINR."""
        max_range = self.tdd.max_tolerated_range_km
        agg = self._make_aggressor(max_range * 5.0)
        result = self.engine.compute(agg)
        if result.interference_fraction > 0 and result.interference_fraction < 1:
            assert result.sinr_with_interference_db <= result.effective_sinr_db
            assert result.effective_sinr_db <= result.sinr_no_interference_db

    def test_elevated_duct_worse_than_surface(self):
        """Elevated duct (lower β) should cause more interference at long range."""
        d = 600.0
        agg_surf = self._make_aggressor(d, DuctType.SURFACE)
        agg_elev = self._make_aggressor(d, DuctType.ELEVATED)
        r_surf = self.engine.compute(agg_surf)
        r_elev = self.engine.compute(agg_elev)
        # Elevated duct: lower path loss slope → stronger interference
        assert r_elev.interference_power_dbm >= r_surf.interference_power_dbm


class TestSweepDistances:
    def setup_method(self):
        self.engine = make_engine()
        self.agg_tmpl = AggressorConfig(
            tx_power_dbm=43.0,
            tx_gain_dbi=15.0,
            distance_km=100.0,
            duct=DUCT_PRESETS[DuctType.SURFACE],
        )

    def test_sweep_returns_correct_length(self):
        distances = np.array([100.0, 200.0, 300.0, 400.0])
        results = self.engine.sweep_distances(self.agg_tmpl, distances)
        assert len(results) == 4

    def test_sweep_distances_match(self):
        distances = np.linspace(50, 500, 10)
        results = self.engine.sweep_distances(self.agg_tmpl, distances)
        for r, d in zip(results, distances):
            assert abs(r.distance_km - d) < 0.01

    def test_extract_arrays_shapes(self):
        distances = np.linspace(50, 500, 20)
        results = self.engine.sweep_distances(self.agg_tmpl, distances)
        arrays = RemoteInterferenceEngine.extract_arrays(results)
        for key, arr in arrays.items():
            assert len(arr) == 20, f"Array '{key}' has wrong length"
