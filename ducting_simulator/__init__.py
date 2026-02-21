"""
TDD Atmospheric Ducting Remote Interference Simulator

Models how atmospheric ducting causes remote BS-to-BS interference
in TDD networks, quantifying UL SINR degradation and throughput loss.

References:
    - 3GPP TR 38.901: Channel model 0.5–100 GHz
    - 3GPP TR 38.866: Remote Interference Management
    - ITU-R P.452: Prediction of interference between stations
    - ITU-R P.834: Effects of tropospheric refraction on radiowave propagation
"""

from .channel_model import DuctingChannelModel, DuctType
from .tdd_frame import TDDFrameConfig, NRNumerology
from .interference import RemoteInterferenceEngine
from .throughput import ThroughputEngine
from .visualization import SimulationVisualizer

__version__ = "1.0.0"
__all__ = [
    "DuctingChannelModel",
    "DuctType",
    "TDDFrameConfig",
    "NRNumerology",
    "RemoteInterferenceEngine",
    "ThroughputEngine",
    "SimulationVisualizer",
]
