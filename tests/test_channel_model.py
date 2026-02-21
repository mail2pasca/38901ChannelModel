"""
Unit tests for DuctingChannelModel.
"""

import math
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ducting_simulator.channel_model import (
    DuctingChannelModel,
    DuctType,
    DUCT_PRESETS,
    DuctParameters,
)


class TestFreeSpacePathLoss:
    def setup_method(self):
        self.model = DuctingChannelModel(frequency_hz=3.5e9)

    def test_fspl_increases_with_distance(self):
        pl_100 = self.model.free_space_path_loss_db(100.0)
        pl_200 = self.model.free_space_path_loss_db(200.0)
        assert pl_200 > pl_100, "Path loss must increase with distance"

    def test_fspl_doubles_with_distance_6db(self):
        """Doubling distance adds ~6 dB in free space."""
        pl_100 = self.model.free_space_path_loss_db(100.0)
        pl_200 = self.model.free_space_path_loss_db(200.0)
        diff = pl_200 - pl_100
        assert abs(diff - 6.0) < 0.5, f"Expected ~6 dB, got {diff:.2f} dB"

    def test_fspl_positive(self):
        pl = self.model.free_space_path_loss_db(1.0)
        assert pl > 0

    def test_fspl_raises_on_zero_distance(self):
        with pytest.raises(ValueError):
            self.model.free_space_path_loss_db(0.0)

    def test_fspl_raises_on_negative_distance(self):
        with pytest.raises(ValueError):
            self.model.free_space_path_loss_db(-10.0)


class TestNormalPathLoss:
    def setup_method(self):
        self.model = DuctingChannelModel(frequency_hz=3.5e9)

    def test_normal_pl_close_to_fspl_at_short_range(self):
        """At 1 km, normal PL should be close to FSPL (small absorption correction)."""
        pl_norm = self.model.normal_path_loss_db(1.0)
        pl_fspl = self.model.free_space_path_loss_db(1.0)
        # Normal model adds atmospheric absorption – should be slightly higher
        assert pl_norm >= pl_fspl - 1.0, "Normal PL should be ≥ FSPL (minus a small tolerance)"

    def test_normal_pl_increases_with_distance(self):
        pl1 = self.model.normal_path_loss_db(50.0)
        pl2 = self.model.normal_path_loss_db(500.0)
        assert pl2 > pl1


class TestDuctingPathLoss:
    def setup_method(self):
        self.model = DuctingChannelModel(frequency_hz=3.5e9)

    def test_ducting_pl_less_than_normal_at_long_range(self):
        """Ducting reduces path loss at long distances."""
        duct = DUCT_PRESETS[DuctType.SURFACE]
        d = 300.0
        pl_norm = self.model.normal_path_loss_db(d)
        pl_duct = self.model.ducting_path_loss_db(d, duct)
        assert pl_duct < pl_norm, (
            f"Ducting PL ({pl_duct:.1f} dB) should be less than normal ({pl_norm:.1f} dB) at {d} km"
        )

    def test_ducting_below_onset_equals_normal(self):
        """Below onset distance (10 km), ducting PL should match normal."""
        duct = DUCT_PRESETS[DuctType.ELEVATED]
        d = 5.0
        pl_norm = self.model.normal_path_loss_db(d)
        pl_duct = self.model.ducting_path_loss_db(d, duct)
        assert abs(pl_duct - pl_norm) < 0.1

    def test_no_duct_matches_normal(self):
        """DuctType.NONE should return normal path loss."""
        duct = DUCT_PRESETS[DuctType.NONE]
        d = 100.0
        pl_norm = self.model.normal_path_loss_db(d)
        pl_duct = self.model.ducting_path_loss_db(d, duct)
        assert abs(pl_duct - pl_norm) < 0.1

    def test_elevated_duct_stronger_than_surface(self):
        """Elevated duct (β=6) is more efficient than surface (β=8): lower PL."""
        duct_elev = DUCT_PRESETS[DuctType.ELEVATED]
        duct_surf = DUCT_PRESETS[DuctType.SURFACE]
        d = 500.0
        pl_elev = self.model.ducting_path_loss_db(d, duct_elev)
        pl_surf = self.model.ducting_path_loss_db(d, duct_surf)
        assert pl_elev < pl_surf, "Elevated duct should have lower PL than surface duct"

    def test_ducting_gain_positive(self):
        """Ducting gain should be positive (ducted path has less loss)."""
        duct = DUCT_PRESETS[DuctType.SURFACE]
        gain = self.model.ducting_gain_db(400.0, duct)
        assert gain > 0

    def test_ducting_gain_increases_with_distance(self):
        """Ducting advantage grows with distance (steeper normal slope)."""
        duct = DUCT_PRESETS[DuctType.SURFACE]
        g200 = self.model.ducting_gain_db(200.0, duct)
        g500 = self.model.ducting_gain_db(500.0, duct)
        assert g500 > g200


class TestPropagationDelay:
    def setup_method(self):
        self.model = DuctingChannelModel()

    def test_delay_1km_approx_3_33us(self):
        delay = self.model.propagation_delay_s(1.0)
        expected = 1e3 / 2.998e8
        assert abs(delay - expected) < 1e-9

    def test_delay_scales_linearly(self):
        d1 = self.model.propagation_delay_s(100.0)
        d2 = self.model.propagation_delay_s(200.0)
        assert abs(d2 / d1 - 2.0) < 0.01


class TestDuctParametersValidation:
    def test_invalid_probability_raises(self):
        with pytest.raises(ValueError):
            DuctParameters(
                duct_type=DuctType.SURFACE,
                duct_height_m=100.0,
                delta_N=-100.0,
                occurrence_probability=1.5,  # invalid
                path_loss_slope_db_dec=8.0,
                absorption_db_per_km=0.004,
                reference_path_loss_db=0.0,
                max_range_km=800.0,
            )

    def test_negative_height_raises(self):
        with pytest.raises(ValueError):
            DuctParameters(
                duct_type=DuctType.SURFACE,
                duct_height_m=-10.0,  # invalid
                delta_N=-100.0,
                occurrence_probability=0.1,
                path_loss_slope_db_dec=8.0,
                absorption_db_per_km=0.004,
                reference_path_loss_db=0.0,
                max_range_km=800.0,
            )
