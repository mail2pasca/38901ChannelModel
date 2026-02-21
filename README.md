# TDD Atmospheric Ducting Remote Interference Simulator

A physics-based simulator modelling how **atmospheric ducting** causes **remote interference** in TDD networks and quantifies the resulting **throughput degradation**.

## Background

### Atmospheric Ducting
Atmospheric ducting is an anomalous radio-wave propagation phenomenon where signals become trapped in low-altitude atmospheric layers (tropospheric ducts). Under normal conditions, signals attenuate quickly with distance. During ducting, a far-away base station (aggressor) may produce received power at the victim BS that is tens of dB stronger than free-space predictions would suggest, crossing hundreds or even thousands of kilometres.

### TDD Remote Interference
In TDD systems (e.g. 5G NR), downlink (DL) and uplink (UL) transmissions share the same frequency band in alternating time slots. A **Guard Period (GP)** is inserted between DL and UL to absorb the two-way propagation delay within the cell.

When an aggressor BS's DL signal reaches a victim BS via a ducting path:
- The propagation delay can far exceed the GP duration.
- The aggressor's DL signal therefore arrives **during the victim's UL receive window**, causing **uplink interference**.
- Each interfered UL symbol suffers SINR degradation → lower MCS → reduced throughput.

### 3GPP Reference
- 3GPP TR 38.901 – Channel model for frequencies from 0.5 GHz to 100 GHz
- 3GPP TS 38.211 – NR physical channels and modulation
- 3GPP TR 38.866 – Remote Interference Management (RIM)

---

## Project Structure

```
38901ChannelModel/
├── requirements.txt
├── run_simulator.py          # Main entry point
└── ducting_simulator/
    ├── __init__.py
    ├── channel_model.py      # Atmospheric ducting path loss model
    ├── tdd_frame.py          # TDD frame & timing model (5G NR)
    ├── interference.py       # Remote interference power & SINR
    ├── throughput.py         # MCS table & throughput degradation
    └── visualization.py      # All plots and summary reports
tests/
    ├── test_channel_model.py
    ├── test_tdd_frame.py
    ├── test_interference.py
    └── test_throughput.py
```

---

## Quick Start

```bash
pip install -r requirements.txt
python run_simulator.py
```

Outputs (saved to `results/`):
- `path_loss_comparison.png`  – Normal vs ducting path loss curves
- `interference_power.png`    – Received interference power at victim BS
- `sinr_degradation.png`      – UL SINR with and without ducting
- `throughput_degradation.png`– Throughput degradation (%) vs distance
- `ducting_heatmap.png`       – Degradation heatmap (distance × duct strength)
- `simulation_summary.txt`    – Tabulated simulation results

---

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| Frequency | 3.5 GHz | NR band n78 |
| Bandwidth | 100 MHz | 5G NR channel BW |
| Numerology | μ=1 (30 kHz SCS) | 5G NR subcarrier spacing |
| TDD pattern | DDDSU | Slot format |
| Guard Period | 142.86 μs (20 symbols) | Max non-ducting range ~21 km |
| BS Tx Power | 43 dBm | Macro BS |
| Antenna Gain | 15 dBi | Sector antenna |
| Ducting range | 100 – 1500 km | Anomalous propagation distance |
| Duct types | Surface, Elevated, Evaporation | ITU-R P.452 derived |
