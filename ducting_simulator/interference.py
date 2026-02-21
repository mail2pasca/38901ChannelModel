"""
Remote Interference Engine

Computes the interference power received at a victim BS from a remote
aggressor BS under ducting conditions, and calculates the resulting
uplink SINR degradation.

Physics summary:
    1.  Aggressor BS transmits DL at power P_tx (dBm) with antenna gain G_tx.
    2.  Signal propagates to victim BS via ducting path with loss PL_duct.
    3.  Victim BS receives the interference at:
            P_rx_dbm = P_tx_dbm + G_tx_dbi - PL_duct_db + G_rx_dbi
    4.  During the victim's UL slot the desired signal from a local UE
        arrives with power P_ue (governed by UE path loss and power control).
    5.  SINR:
            SINR_db = P_ue_dbm - 10·log10( N_w + I_w )
        where N_w, I_w are noise and interference powers in watts.

    6.  Only the timing-overlap fraction of UL symbols are affected.
        The effective SINR averages clean and interfered symbols:
            SINR_eff = (1-f_int)·SINR_clean + f_int·SINR_interfered  [linear]
        where f_int = interference_fraction from TDDFrameConfig.timing_offset_analysis().

Multiple aggressors:
    The engine supports accumulating interference from a list of aggressors
    at different distances, summing their linear power contributions.

References:
    3GPP TR 38.866 v16.0.0, §6.3 – Remote Interference scenario
    3GPP TR 38.901 v17.0.0, §7.4 – Fast fading + large-scale fading
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .channel_model import DuctingChannelModel, DuctParameters, DuctType, DUCT_PRESETS
from .tdd_frame import TDDFrameConfig


@dataclass
class AggressorConfig:
    """
    Parameters of a single remote aggressor base station.

    Attributes:
        tx_power_dbm:  DL transmit power (dBm). Macro BS: 43–46 dBm.
        tx_gain_dbi:   Tx antenna gain toward the victim (dBi).
                       Main-lobe gain for sector antenna ≈ 15–18 dBi.
                       For remote BS whose main beam points away, use ≈ -5 to 5 dBi.
        distance_km:   Distance from aggressor to victim (km).
        duct:          Ducting parameters on this path.
        label:         Optional descriptive label.
    """
    tx_power_dbm: float = 43.0      # 20 W macro BS
    tx_gain_dbi: float = 15.0       # Toward victim (worst case: main lobe)
    distance_km: float = 300.0
    duct: DuctParameters = field(default_factory=lambda: DUCT_PRESETS[DuctType.SURFACE])
    label: str = "Aggressor BS"


@dataclass
class VictimConfig:
    """
    Parameters of the victim base station and its desired UE.

    Attributes:
        rx_gain_dbi:         Victim BS rx antenna gain toward aggressor (dBi).
        ue_rx_power_dbm:     Received power from the desired local UE (dBm).
                             Typically -80 to -95 dBm for a cell-edge UE.
        frequency_hz:        Carrier frequency (Hz).
        antenna_height_m:    Victim BS antenna height (m).
    """
    rx_gain_dbi: float = 15.0
    ue_rx_power_dbm: float = -90.0   # Cell-edge UE
    frequency_hz: float = 3.5e9
    antenna_height_m: float = 30.0


@dataclass
class InterferenceResult:
    """
    Output of a single interference computation.

    Attributes:
        distance_km             : Aggressor–victim distance.
        propagation_delay_us    : One-way propagation delay (µs).
        gp_exceeded             : Whether delay > guard period.
        pl_normal_db            : Path loss under normal propagation (dB).
        pl_ducting_db           : Path loss under ducting (dB).
        ducting_gain_db         : Signal gain from ducting vs. normal (dB).
        interference_power_dbm  : Received interference power at victim (dBm).
        noise_power_dbm         : Thermal + NF noise at victim (dBm).
        sinr_no_interference_db : SINR without any ducting interference (dB).
        sinr_with_interference_db: SINR with ducting interference on affected symbols (dB).
        effective_sinr_db       : Weighted SINR over all UL symbols (dB).
        interference_fraction   : Fraction of UL symbols affected (0–1).
    """
    distance_km: float
    propagation_delay_us: float
    gp_exceeded: bool
    pl_normal_db: float
    pl_ducting_db: float
    ducting_gain_db: float
    interference_power_dbm: float
    noise_power_dbm: float
    sinr_no_interference_db: float
    sinr_with_interference_db: float
    effective_sinr_db: float
    interference_fraction: float

    def __str__(self) -> str:
        gp_str = "YES" if self.gp_exceeded else "NO"
        return (
            f"  Distance         : {self.distance_km:.0f} km\n"
            f"  Prop. delay      : {self.propagation_delay_us:.1f} µs\n"
            f"  GP exceeded      : {gp_str}\n"
            f"  PL (normal)      : {self.pl_normal_db:.1f} dB\n"
            f"  PL (ducting)     : {self.pl_ducting_db:.1f} dB\n"
            f"  Ducting gain     : {self.ducting_gain_db:.1f} dB\n"
            f"  Interference pwr : {self.interference_power_dbm:.1f} dBm\n"
            f"  Noise power      : {self.noise_power_dbm:.1f} dBm\n"
            f"  SINR (clean)     : {self.sinr_no_interference_db:.1f} dB\n"
            f"  SINR (interfered): {self.sinr_with_interference_db:.1f} dB\n"
            f"  SINR (effective) : {self.effective_sinr_db:.1f} dB\n"
            f"  UL symbols hit   : {self.interference_fraction:.1%}\n"
        )


class RemoteInterferenceEngine:
    """
    Computes remote interference characteristics for a victim BS
    under atmospheric ducting conditions.

    Usage:
        engine = RemoteInterferenceEngine(tdd_config, victim_config, channel_model)
        result = engine.compute(aggressor_config)
        results = engine.sweep_distances(aggressor_template, distances_km, duct)
    """

    def __init__(
        self,
        tdd: TDDFrameConfig,
        victim: VictimConfig,
        channel: Optional[DuctingChannelModel] = None,
    ) -> None:
        self.tdd = tdd
        self.victim = victim
        self.channel = channel or DuctingChannelModel(
            frequency_hz=victim.frequency_hz,
            antenna_height_tx_m=30.0,
            antenna_height_rx_m=victim.antenna_height_m,
        )

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def compute(self, aggressor: AggressorConfig) -> InterferenceResult:
        """
        Compute interference and SINR for a single aggressor.
        """
        d = aggressor.distance_km
        duct = aggressor.duct

        # Path losses
        pl_norm = self.channel.normal_path_loss_db(d)
        pl_duct = self.channel.ducting_path_loss_db(d, duct)
        gain = pl_norm - pl_duct   # positive = ducting strengthens signal

        # Received interference power at victim BS (dBm)
        p_rx_dbm = (
            aggressor.tx_power_dbm
            + aggressor.tx_gain_dbi
            - pl_duct
            + self.victim.rx_gain_dbi
        )

        # Noise power
        noise_dbm = self.tdd.noise_power_dbm()

        # Desired UE signal
        p_ue_dbm = self.victim.ue_rx_power_dbm

        # SINR without interference (thermal noise only)
        sinr_clean_db = self._sinr_db(p_ue_dbm, noise_dbm, interference_dbm=None)

        # Timing offset analysis
        timing = self.tdd.timing_offset_analysis(d)
        f_int = timing["interference_fraction"]

        # SINR on interfered symbols (noise + interference)
        if timing["gp_exceeded"] and f_int > 0:
            sinr_int_db = self._sinr_db(p_ue_dbm, noise_dbm, p_rx_dbm)
        else:
            sinr_int_db = sinr_clean_db

        # Effective SINR (linear average over clean + interfered symbols)
        sinr_eff_db = self._effective_sinr_db(sinr_clean_db, sinr_int_db, f_int)

        return InterferenceResult(
            distance_km=d,
            propagation_delay_us=timing["propagation_delay_us"],
            gp_exceeded=timing["gp_exceeded"],
            pl_normal_db=pl_norm,
            pl_ducting_db=pl_duct,
            ducting_gain_db=gain,
            interference_power_dbm=p_rx_dbm,
            noise_power_dbm=noise_dbm,
            sinr_no_interference_db=sinr_clean_db,
            sinr_with_interference_db=sinr_int_db,
            effective_sinr_db=sinr_eff_db,
            interference_fraction=f_int,
        )

    # ------------------------------------------------------------------
    # Sweep helpers
    # ------------------------------------------------------------------

    def sweep_distances(
        self,
        aggressor_template: AggressorConfig,
        distances_km: np.ndarray,
        duct: Optional[DuctParameters] = None,
    ) -> List[InterferenceResult]:
        """
        Run compute() over a range of distances.

        Args:
            aggressor_template: Base aggressor parameters (distance will be overridden).
            distances_km:       Array of distances to evaluate.
            duct:               Override duct on all aggressors (optional).
        """
        results = []
        for d in distances_km:
            agg = AggressorConfig(
                tx_power_dbm=aggressor_template.tx_power_dbm,
                tx_gain_dbi=aggressor_template.tx_gain_dbi,
                distance_km=float(d),
                duct=duct if duct is not None else aggressor_template.duct,
                label=aggressor_template.label,
            )
            results.append(self.compute(agg))
        return results

    def sweep_duct_strength(
        self,
        aggressor_template: AggressorConfig,
        distance_km: float,
        duct_types: List[DuctParameters],
    ) -> List[Tuple[str, InterferenceResult]]:
        """
        Evaluate interference at a fixed distance across different duct types.

        Returns list of (duct_label, InterferenceResult) tuples.
        """
        results = []
        for duct in duct_types:
            agg = AggressorConfig(
                tx_power_dbm=aggressor_template.tx_power_dbm,
                tx_gain_dbi=aggressor_template.tx_gain_dbi,
                distance_km=distance_km,
                duct=duct,
                label=duct.description,
            )
            r = self.compute(agg)
            results.append((duct.description, r))
        return results

    # ------------------------------------------------------------------
    # Extraction helpers for vectorised plotting
    # ------------------------------------------------------------------

    @staticmethod
    def extract_arrays(results: List[InterferenceResult]) -> dict:
        """
        Flatten a list of InterferenceResults into numpy arrays for plotting.
        """
        return {
            "distance_km": np.array([r.distance_km for r in results]),
            "pl_normal_db": np.array([r.pl_normal_db for r in results]),
            "pl_ducting_db": np.array([r.pl_ducting_db for r in results]),
            "ducting_gain_db": np.array([r.ducting_gain_db for r in results]),
            "interference_power_dbm": np.array([r.interference_power_dbm for r in results]),
            "noise_power_dbm": np.array([r.noise_power_dbm for r in results]),
            "sinr_clean_db": np.array([r.sinr_no_interference_db for r in results]),
            "sinr_interfered_db": np.array([r.sinr_with_interference_db for r in results]),
            "sinr_effective_db": np.array([r.effective_sinr_db for r in results]),
            "interference_fraction": np.array([r.interference_fraction for r in results]),
            "gp_exceeded": np.array([r.gp_exceeded for r in results]),
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _dbm_to_w(dbm: float) -> float:
        return 10.0 ** (dbm / 10.0) * 1e-3

    @staticmethod
    def _w_to_dbm(w: float) -> float:
        if w <= 0:
            return -200.0
        return 10.0 * np.log10(w / 1e-3)

    def _sinr_db(
        self,
        signal_dbm: float,
        noise_dbm: float,
        interference_dbm: Optional[float],
    ) -> float:
        """Compute SINR in dB from component powers in dBm."""
        s_w = self._dbm_to_w(signal_dbm)
        n_w = self._dbm_to_w(noise_dbm)
        i_w = self._dbm_to_w(interference_dbm) if interference_dbm is not None else 0.0
        denom = n_w + i_w
        if denom <= 0 or s_w <= 0:
            return -30.0
        return 10.0 * np.log10(s_w / denom)

    def _effective_sinr_db(
        self,
        sinr_clean_db: float,
        sinr_interfered_db: float,
        interference_fraction: float,
    ) -> float:
        """
        Linear average of SINR over clean and interfered symbol fractions.
        """
        f = interference_fraction
        sinr_clean_lin = 10.0 ** (sinr_clean_db / 10.0)
        sinr_int_lin = 10.0 ** (sinr_interfered_db / 10.0)
        sinr_eff_lin = (1.0 - f) * sinr_clean_lin + f * sinr_int_lin
        return 10.0 * np.log10(max(sinr_eff_lin, 1e-10))
