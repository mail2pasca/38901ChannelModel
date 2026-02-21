#!/usr/bin/env python3
"""
TDD Atmospheric Ducting Remote Interference Simulator
=====================================================

Main simulation entry-point.  Runs a full suite of scenarios:

  • Path loss comparison (normal vs ducting) over 10–1500 km
  • Received interference power at victim BS
  • UL SINR degradation for each duct type
  • Throughput degradation (Mbps + %) vs aggressor distance
  • 2-D heatmap over distance × duct strength
  • TDD timing diagram illustrating GP violation
  • Text summary report

Usage:
    python run_simulator.py [--freq 3500] [--bw 100] [--pattern DDDSU]
                            [--mu 1] [--gp-symbols 2] [--ue-power -90]
                            [--output results/]

All outputs are saved to the `--output` directory.
"""

import argparse
import os
import sys

import numpy as np

from ducting_simulator import (
    DuctingChannelModel,
    DuctType,
    NRNumerology,
    TDDFrameConfig,
    RemoteInterferenceEngine,
    ThroughputEngine,
    SimulationVisualizer,
)
from ducting_simulator.channel_model import (
    DUCT_PRESETS,
    DuctParameters,
    build_ducting_scenarios,
)
from ducting_simulator.interference import AggressorConfig, VictimConfig
from ducting_simulator.tdd_frame import SpecialSlotConfig


# ---------------------------------------------------------------------------
# Simulation configuration defaults
# ---------------------------------------------------------------------------

DEFAULT_FREQ_MHZ = 3500.0        # 3.5 GHz (NR band n78)
DEFAULT_BW_MHZ = 100.0           # 100 MHz channel bandwidth
DEFAULT_PATTERN = "DDDSU"        # 5-slot TDD period
DEFAULT_MU = 1                   # Numerology μ=1 (30 kHz SCS)
DEFAULT_GP_SYMBOLS = 2           # Guard Period symbols in special slot
DEFAULT_UE_POWER_DBM = -90.0     # Cell-edge UE received power
DEFAULT_BS_TX_POWER_DBM = 43.0   # Aggressor BS Tx power (20 W)
DEFAULT_BS_GAIN_DBI = 15.0       # Aggressor BS antenna gain toward victim
DEFAULT_OUTPUT_DIR = "results"


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TDD Atmospheric Ducting Remote Interference Simulator"
    )
    parser.add_argument("--freq", type=float, default=DEFAULT_FREQ_MHZ,
                        help="Carrier frequency (MHz), default=3500")
    parser.add_argument("--bw", type=float, default=DEFAULT_BW_MHZ,
                        help="Channel bandwidth (MHz), default=100")
    parser.add_argument("--pattern", type=str, default=DEFAULT_PATTERN,
                        help="TDD slot pattern e.g. DDDSU, default=DDDSU")
    parser.add_argument("--mu", type=int, default=DEFAULT_MU, choices=[0, 1, 2, 3],
                        help="NR numerology μ, default=1")
    parser.add_argument("--gp-symbols", type=int, default=DEFAULT_GP_SYMBOLS,
                        help="Guard Period symbols in special slot (1–12), default=2")
    parser.add_argument("--ue-power", type=float, default=DEFAULT_UE_POWER_DBM,
                        help="Desired UE Rx power at victim BS (dBm), default=-90")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_DIR,
                        help="Output directory, default=results/")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Build simulation objects
# ---------------------------------------------------------------------------

def build_tdd_config(args: argparse.Namespace) -> TDDFrameConfig:
    pattern = args.pattern.upper()
    gp_sym = args.gp_symbols
    n_special = pattern.count("S")
    n_dl = pattern.count("D")
    n_ul = pattern.count("U")

    if n_special == 0:
        print("[WARN] Pattern has no 'S' slot – adding one.")
        pattern = pattern + "S"
        n_special = 1

    # Allocate remaining symbols in special slot
    total = 14
    ul_sym = 2
    dl_sym = total - gp_sym - ul_sym
    if dl_sym < 1:
        dl_sym = 1
        ul_sym = total - gp_sym - dl_sym

    special = SpecialSlotConfig(dl_symbols=dl_sym, gp_symbols=gp_sym, ul_symbols=ul_sym)

    return TDDFrameConfig(
        mu=NRNumerology(args.mu),
        pattern=pattern,
        special_slot=special,
        tx_rx_switch_us=20.0,
        bandwidth_mhz=args.bw,
        noise_figure_db=7.0,
    )


def build_channel_model(args: argparse.Namespace) -> DuctingChannelModel:
    return DuctingChannelModel(
        frequency_hz=args.freq * 1e6,
        antenna_height_tx_m=30.0,
        antenna_height_rx_m=30.0,
    )


def build_aggressor_template(args: argparse.Namespace) -> AggressorConfig:
    return AggressorConfig(
        tx_power_dbm=DEFAULT_BS_TX_POWER_DBM,
        tx_gain_dbi=DEFAULT_BS_GAIN_DBI,
        distance_km=300.0,   # placeholder – swept in simulation
        duct=DUCT_PRESETS[DuctType.SURFACE],
    )


def build_victim_config(args: argparse.Namespace) -> VictimConfig:
    return VictimConfig(
        rx_gain_dbi=15.0,
        ue_rx_power_dbm=args.ue_power,
        frequency_hz=args.freq * 1e6,
        antenna_height_m=30.0,
    )


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

def run_simulation(args: argparse.Namespace) -> None:
    print("=" * 65)
    print(" TDD Atmospheric Ducting Remote Interference Simulator")
    print("=" * 65)

    # Build core objects
    tdd = build_tdd_config(args)
    channel = build_channel_model(args)
    aggressor_tmpl = build_aggressor_template(args)
    victim = build_victim_config(args)

    print("\n[CONFIG] TDD Frame:")
    print(tdd.summary())
    print(f"\n[CONFIG] Carrier       : {args.freq:.0f} MHz")
    print(f"[CONFIG] Bandwidth     : {args.bw:.0f} MHz")
    print(f"[CONFIG] UE Rx power   : {args.ue_power:.0f} dBm")
    print(f"[CONFIG] Output dir    : {args.output}/\n")

    # Ducting scenarios
    duct_scenarios = build_ducting_scenarios()  # dict: label → DuctParameters

    # Distance sweep: 10 km to 1500 km, log-spaced for smooth curves
    distances_km = np.concatenate([
        np.linspace(10, 100, 50),
        np.linspace(100, 500, 80),
        np.linspace(500, 1500, 50),
    ])

    engine = RemoteInterferenceEngine(tdd, victim, channel)

    # UL fraction and throughput engine
    ul_frac = tdd.ul_slot_fraction + (
        tdd.special_slot.ul_symbols / tdd.timing.symbols_per_slot
        * tdd.pattern.count("S") / len(tdd.pattern)
    )
    tp_engine = ThroughputEngine(
        bandwidth_mhz=args.bw,
        ul_symbol_fraction=ul_frac,
        bler_target=0.10,
        overhead_factor=0.85,
    )

    # Visualizer
    viz = SimulationVisualizer(output_dir=args.output, dpi=150)
    viz.set_frequency_mhz(args.freq)

    # ---------------------------------------------------------------
    # 1. Path loss sweep
    # ---------------------------------------------------------------
    print("[SIM] Computing path loss curves...")
    pl_curves: dict = {}
    for label, duct in duct_scenarios.items():
        _, pl_duct, _ = channel.scan_distances(distances_km, duct)
        pl_curves[label] = pl_duct
    # Overwrite "No Ducting" with the pure normal path loss
    pl_normal = np.array([channel.normal_path_loss_db(d) for d in distances_km])
    pl_curves["No Ducting"] = pl_normal

    path_loss_fig = viz.plot_path_loss(distances_km, pl_curves, tdd)
    print(f"  → {path_loss_fig}")

    # ---------------------------------------------------------------
    # 2. Interference power and SINR sweeps per duct type
    # ---------------------------------------------------------------
    print("[SIM] Computing interference power and SINR...")
    all_int_results = {}
    all_tp_results = {}

    for label, duct in duct_scenarios.items():
        results = engine.sweep_distances(aggressor_tmpl, distances_km, duct=duct)
        all_int_results[label] = results
        tp_results = tp_engine.compute_from_list(results)
        all_tp_results[label] = tp_results

    noise_dbm = tdd.noise_power_dbm()

    interference_fig = viz.plot_interference_power(all_int_results, tdd, noise_dbm)
    print(f"  → {interference_fig}")

    sinr_fig = viz.plot_sinr_degradation(all_int_results, tdd)
    print(f"  → {sinr_fig}")

    tp_fig = viz.plot_throughput_degradation(all_tp_results, tdd)
    print(f"  → {tp_fig}")

    # ---------------------------------------------------------------
    # 3. Heatmap: distance × duct slope
    # ---------------------------------------------------------------
    print("[SIM] Computing degradation heatmap...")

    # Sweep over duct slope β (dB/decade) and distance
    heat_distances = np.linspace(50, 1500, 60)
    duct_slopes = np.linspace(5.0, 20.0, 40)   # β from 5 (very strong) to 20 (free space)

    degradation_matrix = np.zeros((len(duct_slopes), len(heat_distances)))

    for i, beta in enumerate(duct_slopes):
        # Build a custom DuctParameters for this β
        custom_duct = DuctParameters(
            duct_type=DuctType.SURFACE,
            duct_height_m=200.0,
            delta_N=-150.0,
            occurrence_probability=1.0,
            path_loss_slope_db_dec=beta,
            absorption_db_per_km=0.004,
            reference_path_loss_db=0.0,
            max_range_km=1500.0,
            description=f"β={beta:.1f} dB/dec",
        )
        results = engine.sweep_distances(aggressor_tmpl, heat_distances, duct=custom_duct)
        tp_res = tp_engine.compute_from_list(results)
        arr = ThroughputEngine.extract_arrays(tp_res)
        degradation_matrix[i, :] = arr["throughput_degradation_pct"]

    heatmap_fig = viz.plot_degradation_heatmap(
        heat_distances, duct_slopes, degradation_matrix,
        gp_line_km=tdd.max_tolerated_range_km,
    )
    print(f"  → {heatmap_fig}")

    # ---------------------------------------------------------------
    # 4. TDD timing diagram
    # ---------------------------------------------------------------
    print("[SIM] Generating TDD timing diagram...")
    example_distances = [
        tdd.max_tolerated_range_km * 0.5,   # well within GP
        tdd.max_tolerated_range_km,          # exactly at GP limit
        tdd.max_tolerated_range_km * 3.0,   # beyond GP (ducting victim)
        tdd.max_tolerated_range_km * 10.0,  # very far (strong ducting)
    ]
    timing_fig = viz.plot_guard_period_timing(tdd, example_distances)
    print(f"  → {timing_fig}")

    # ---------------------------------------------------------------
    # 5. Summary report
    # ---------------------------------------------------------------
    print("[SIM] Writing summary report...")
    key_distances = [50, 100, 200, 300, 500, 750, 1000, 1500]
    report_path = viz.write_summary_report(
        tdd=tdd,
        all_int_results=all_int_results,
        all_tp_results=all_tp_results,
        key_distances_km=key_distances,
    )
    print(f"  → {report_path}")

    # ---------------------------------------------------------------
    # 6. Print console highlights
    # ---------------------------------------------------------------
    print("\n" + "=" * 65)
    print(" SIMULATION HIGHLIGHTS")
    print("=" * 65)
    print(f"  Guard Period        : {tdd.guard_period_us:.1f} µs "
          f"({tdd.guard_period_symbols} symbols)")
    print(f"  Max safe range      : {tdd.max_tolerated_range_km:.1f} km "
          f"(no ducting interference below this distance)")
    print()

    # Print degradation at key distances for Surface Duct
    if "Surface Duct" in all_tp_results:
        print("  Surface Duct – UL Throughput Degradation:")
        tp_arr = ThroughputEngine.extract_arrays(all_tp_results["Surface Duct"])
        dists_arr = tp_arr["distance_km"]
        for target_d in [100, 200, 300, 500, 1000]:
            idx = int(np.argmin(np.abs(dists_arr - target_d)))
            deg = tp_arr["throughput_degradation_pct"][idx]
            tp_cl = tp_arr["throughput_clean_mbps"][idx]
            tp_dg = tp_arr["throughput_degraded_mbps"][idx]
            flag = "  *GP exceeded*" if dists_arr[idx] > tdd.max_tolerated_range_km else ""
            print(f"    {target_d:5.0f} km: {tp_cl:.2f} → {tp_dg:.2f} Mbps  "
                  f"(−{deg:.1f}%){flag}")

    print("\n" + "=" * 65)
    print(f" All outputs saved to: {os.path.abspath(args.output)}/")
    print("=" * 65)


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    run_simulation(args)
