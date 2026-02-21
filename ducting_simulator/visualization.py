"""
Simulation Visualizer

Produces all plots and the summary report for the TDD Ducting
Remote Interference Simulator.

Plots generated:
    1. path_loss_comparison.png     – Normal vs ducting path loss curves
    2. interference_power.png       – Interference power at victim (dBm)
    3. sinr_degradation.png         – UL SINR clean vs effective
    4. throughput_degradation.png   – Throughput (Mbps) and degradation (%)
    5. ducting_heatmap.png          – Degradation heatmap over distance × duct slope
    6. guard_period_diagram.png     – TDD slot timing and GP illustration
    7. simulation_summary.txt       – Tabulated key metrics
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend for server/CI use
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import MaxNLocator

from .channel_model import DuctParameters, DuctType, DUCT_PRESETS
from .tdd_frame import TDDFrameConfig
from .interference import InterferenceResult, RemoteInterferenceEngine
from .throughput import ThroughputResult


# Colour palette (colour-blind friendly)
COLOURS = {
    "No Ducting": "#2C7BB6",
    "Evaporation Duct": "#ABD9E9",
    "Surface Duct": "#FDAE61",
    "Elevated Duct": "#D7191C",
    "clean": "#2C7BB6",
    "degraded": "#D7191C",
    "gp_region": "#fee8c8",
    "interference_start": "#e34a33",
}


class SimulationVisualizer:
    """
    Generates all simulation output plots and a text summary report.

    Parameters:
        output_dir: Directory where figures and reports are saved.
        dpi:        Figure DPI for saved images.
        fig_size:   Default figure size (width, height) in inches.
    """

    def __init__(
        self,
        output_dir: str = "results",
        dpi: int = 150,
        fig_size: tuple = (12, 6),
    ) -> None:
        self.output_dir = output_dir
        self.dpi = dpi
        self.fig_size = fig_size
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Plot 1: Path Loss Comparison
    # ------------------------------------------------------------------

    def plot_path_loss(
        self,
        distances_km: np.ndarray,
        pl_curves: Dict[str, np.ndarray],
        tdd: TDDFrameConfig,
        filename: str = "path_loss_comparison.png",
    ) -> str:
        """Plot normal vs ducting path loss (dB) over distance."""
        fig, ax = plt.subplots(figsize=self.fig_size)

        styles = {
            "No Ducting": {"ls": "-",  "lw": 2.5, "color": COLOURS["No Ducting"]},
            "Evaporation Duct": {"ls": "--", "lw": 2.0, "color": COLOURS["Evaporation Duct"]},
            "Surface Duct": {"ls": "-.", "lw": 2.0, "color": COLOURS["Surface Duct"]},
            "Elevated Duct": {"ls": ":",  "lw": 2.5, "color": COLOURS["Elevated Duct"]},
        }

        for label, pl_db in pl_curves.items():
            style = styles.get(label, {"ls": "-", "lw": 1.5, "color": "gray"})
            ax.plot(distances_km, pl_db, label=label, **style)

        # Mark GP boundary
        d_gp = tdd.max_tolerated_range_km
        ax.axvline(d_gp, color="green", ls="--", lw=1.5, alpha=0.8)
        ax.text(
            d_gp + 5, ax.get_ylim()[0] + 5 if ax.get_ylim()[0] > -200 else 60,
            f"GP limit\n{d_gp:.0f} km",
            color="green", fontsize=9, va="bottom"
        )

        ax.set_xlabel("Distance (km)", fontsize=12)
        ax.set_ylabel("Path Loss (dB)", fontsize=12)
        ax.set_title(
            "Propagation Path Loss: Normal vs Atmospheric Ducting\n"
            f"(f = {self.channel_mhz:.0f} MHz, BS height = 30 m)",
            fontsize=13,
        )
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(distances_km[0], distances_km[-1])

        # Inset showing ducting gain zone
        self._add_ducting_gain_inset(ax, distances_km, pl_curves)

        path = os.path.join(self.output_dir, filename)
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # ------------------------------------------------------------------
    # Plot 2: Interference Power
    # ------------------------------------------------------------------

    def plot_interference_power(
        self,
        all_results: Dict[str, List[InterferenceResult]],
        tdd: TDDFrameConfig,
        noise_power_dbm: float,
        filename: str = "interference_power.png",
    ) -> str:
        """Plot received interference power at victim BS vs distance."""
        fig, ax = plt.subplots(figsize=self.fig_size)

        for label, results in all_results.items():
            arr = RemoteInterferenceEngine.extract_arrays(results)
            style = self._duct_style(label)
            ax.plot(arr["distance_km"], arr["interference_power_dbm"],
                    label=label, **style)

        # Noise floor
        ax.axhline(noise_power_dbm, color="black", ls=":", lw=1.5, alpha=0.8,
                   label=f"Noise floor ({noise_power_dbm:.0f} dBm)")

        # GP boundary
        d_gp = tdd.max_tolerated_range_km
        ax.axvline(d_gp, color="green", ls="--", lw=1.5, alpha=0.8,
                   label=f"GP limit ({d_gp:.0f} km)")

        ax.set_xlabel("Aggressor–Victim Distance (km)", fontsize=12)
        ax.set_ylabel("Received Interference Power (dBm)", fontsize=12)
        ax.set_title(
            "Remote Interference Power at Victim BS vs Distance\n"
            "Aggressor: 43 dBm Tx, 15 dBi Gain",
            fontsize=13,
        )
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        path = os.path.join(self.output_dir, filename)
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # ------------------------------------------------------------------
    # Plot 3: SINR Degradation
    # ------------------------------------------------------------------

    def plot_sinr_degradation(
        self,
        all_results: Dict[str, List[InterferenceResult]],
        tdd: TDDFrameConfig,
        filename: str = "sinr_degradation.png",
    ) -> str:
        """Plot effective UL SINR with and without interference."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

        for label, results in all_results.items():
            arr = RemoteInterferenceEngine.extract_arrays(results)
            style = self._duct_style(label)
            ax1.plot(arr["distance_km"], arr["sinr_effective_db"],
                     label=label, **style)
            ax2.plot(arr["distance_km"], arr["interference_fraction"] * 100.0,
                     label=label, **style)

        # Clean SINR reference (from first result set)
        first_arr = RemoteInterferenceEngine.extract_arrays(list(all_results.values())[0])
        ax1.plot(first_arr["distance_km"], first_arr["sinr_clean_db"],
                 label="Baseline (no interference)", color="black", ls="-", lw=2.0)

        # GP boundary
        d_gp = tdd.max_tolerated_range_km
        for ax in (ax1, ax2):
            ax.axvline(d_gp, color="green", ls="--", lw=1.5, alpha=0.8)
            ax.grid(True, alpha=0.3)

        ax1.set_ylabel("Effective UL SINR (dB)", fontsize=12)
        ax1.set_title(
            "UL SINR Degradation Due to Atmospheric Ducting Remote Interference",
            fontsize=13
        )
        ax1.legend(fontsize=9)

        ax2.set_ylabel("UL Symbols Affected (%)", fontsize=12)
        ax2.set_xlabel("Aggressor–Victim Distance (km)", fontsize=12)
        ax2.legend(fontsize=9)
        ax2.set_ylim(0, 105)

        # Annotate GP limit on both axes
        y1_mid = (ax1.get_ylim()[0] + ax1.get_ylim()[1]) / 2
        ax1.text(d_gp + 3, y1_mid, f"GP = {tdd.guard_period_us:.0f} µs\n({d_gp:.0f} km)",
                 color="green", fontsize=8)

        path = os.path.join(self.output_dir, filename)
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # ------------------------------------------------------------------
    # Plot 4: Throughput Degradation
    # ------------------------------------------------------------------

    def plot_throughput_degradation(
        self,
        all_tp_results: Dict[str, List[ThroughputResult]],
        tdd: TDDFrameConfig,
        filename: str = "throughput_degradation.png",
    ) -> str:
        """Plot throughput (Mbps) and degradation (%) vs distance."""
        from .throughput import ThroughputEngine

        fig = plt.figure(figsize=(14, 10))
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.35)
        ax_tp = fig.add_subplot(gs[0, :])    # Throughput (full width)
        ax_deg = fig.add_subplot(gs[1, 0])   # Degradation %
        ax_mcs = fig.add_subplot(gs[1, 1])   # MCS index

        d_gp = tdd.max_tolerated_range_km

        for label, tp_results in all_tp_results.items():
            arr = ThroughputEngine.extract_arrays(tp_results)
            style = self._duct_style(label)

            ax_tp.plot(arr["distance_km"], arr["throughput_degraded_mbps"],
                       label=label, **style)
            ax_deg.plot(arr["distance_km"], arr["throughput_degradation_pct"],
                        label=label, **style)
            ax_mcs.plot(arr["distance_km"], arr["mcs_degraded"],
                        label=label, **style)

        # Baseline (first entry)
        first_arr = ThroughputEngine.extract_arrays(list(all_tp_results.values())[0])
        ax_tp.plot(first_arr["distance_km"], first_arr["throughput_clean_mbps"],
                   label="Baseline (no interference)", color="black", lw=2.0, ls="-")
        ax_mcs.plot(first_arr["distance_km"], first_arr["mcs_clean"],
                    label="Baseline MCS", color="black", lw=2.0, ls="-")

        for ax in (ax_tp, ax_deg, ax_mcs):
            ax.axvline(d_gp, color="green", ls="--", lw=1.5, alpha=0.8)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        ax_tp.set_title(
            "UL Throughput with Ducting Remote Interference\n"
            f"(BW={tdd.bandwidth_mhz:.0f} MHz, Pattern={tdd.pattern})",
            fontsize=12
        )
        ax_tp.set_ylabel("UL Throughput (Mbps)", fontsize=11)
        ax_tp.set_xlabel("Aggressor–Victim Distance (km)", fontsize=11)

        ax_deg.set_title("Throughput Degradation (%)", fontsize=11)
        ax_deg.set_ylabel("Degradation (%)", fontsize=11)
        ax_deg.set_xlabel("Aggressor–Victim Distance (km)", fontsize=11)
        ax_deg.set_ylim(0, 105)

        ax_mcs.set_title("MCS Index Selected", fontsize=11)
        ax_mcs.set_ylabel("MCS Index", fontsize=11)
        ax_mcs.set_xlabel("Aggressor–Victim Distance (km)", fontsize=11)
        ax_mcs.yaxis.set_major_locator(MaxNLocator(integer=True))

        path = os.path.join(self.output_dir, filename)
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # ------------------------------------------------------------------
    # Plot 5: Heatmap
    # ------------------------------------------------------------------

    def plot_degradation_heatmap(
        self,
        distances_km: np.ndarray,
        duct_slopes: np.ndarray,
        degradation_matrix: np.ndarray,
        gp_line_km: float,
        filename: str = "ducting_heatmap.png",
    ) -> str:
        """
        Plot a 2-D heatmap of throughput degradation as a function of
        aggressor distance (x) and duct path-loss slope β (y).

        Args:
            distances_km:       1-D array of distances.
            duct_slopes:        1-D array of β values (dB/decade).
            degradation_matrix: 2-D array, shape (len(duct_slopes), len(distances_km)).
            gp_line_km:         GP boundary distance (km).
        """
        fig, ax = plt.subplots(figsize=(12, 7))

        levels = np.arange(0, 105, 5)
        cmap = plt.cm.RdYlGn_r
        norm = BoundaryNorm(levels, ncolors=cmap.N, clip=True)

        c = ax.contourf(
            distances_km,
            duct_slopes,
            degradation_matrix,
            levels=levels,
            cmap=cmap,
            norm=norm,
        )
        cs = ax.contour(
            distances_km,
            duct_slopes,
            degradation_matrix,
            levels=[10, 25, 50, 75, 90],
            colors="white",
            linewidths=0.8,
            linestyles="--",
        )
        ax.clabel(cs, fmt="%d%%", fontsize=8)

        cbar = fig.colorbar(c, ax=ax, pad=0.02)
        cbar.set_label("Throughput Degradation (%)", fontsize=11)

        ax.axvline(gp_line_km, color="cyan", ls="--", lw=2.0, label=f"GP limit ({gp_line_km:.0f} km)")

        # Annotate known duct types
        duct_annotations = {
            "Elevated\nDuct (~6 dB/dec)": 6.0,
            "Surface\nDuct (~8 dB/dec)": 8.0,
            "Evaporation\nDuct (~10 dB/dec)": 10.0,
            "Free\nSpace (20 dB/dec)": 20.0,
        }
        for txt, slope in duct_annotations.items():
            if duct_slopes[0] <= slope <= duct_slopes[-1]:
                ax.annotate(
                    txt,
                    xy=(distances_km[-1] * 0.92, slope),
                    fontsize=7.5,
                    color="white",
                    ha="right",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.5),
                )

        ax.set_xlabel("Aggressor–Victim Distance (km)", fontsize=12)
        ax.set_ylabel("Duct Path Loss Slope β (dB/decade)", fontsize=12)
        ax.set_title(
            "UL Throughput Degradation Heatmap\n"
            "Ducting Strength (β) vs Aggressor Distance",
            fontsize=13
        )
        ax.legend(fontsize=10)

        path = os.path.join(self.output_dir, filename)
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        return path

    # ------------------------------------------------------------------
    # Plot 6: TDD Guard Period Timing Diagram
    # ------------------------------------------------------------------

    def plot_guard_period_timing(
        self,
        tdd: TDDFrameConfig,
        example_distances_km: List[float],
        filename: str = "guard_period_diagram.png",
    ) -> str:
        """
        Illustrate TDD slot structure and how ducting-delayed signals
        fall into UL slots, causing interference.
        """
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.set_xlim(0, 3.5)
        ax.set_ylim(-len(example_distances_km) - 0.5, 2.5)
        ax.axis("off")

        sym_dur = tdd.symbol_duration_us
        slot_dur = tdd.slot_duration_us
        gp_dur = tdd.guard_period_us
        gp_symbols = tdd.guard_period_gp_symbols if hasattr(tdd, 'guard_period_gp_symbols') else tdd.special_slot.gp_symbols
        dl_symbols = tdd.special_slot.dl_symbols
        ul_symbols = tdd.special_slot.ul_symbols

        # Time scale: 0–3.5 ms = 3500 µs, map to x-axis 0–3.5
        scale = 3.5 / 3500.0  # x-axis units per µs

        def us_to_x(t_us):
            return t_us * scale

        # Draw aggressor BS slot (top)
        colors = {"D": "#2C7BB6", "U": "#1A9641", "S_dl": "#2C7BB6",
                  "S_gp": "#CCCCCC", "S_ul": "#1A9641"}

        row_y = 1.5
        ax.text(-0.05, row_y, "Aggressor\nBS (DL tx)", ha="right", va="center",
                fontsize=9, fontweight="bold")

        # Draw two slots: D, S
        t_cursor = 0.0
        for slot_type in ["D", "S"]:
            if slot_type == "D":
                rect = mpatches.FancyBboxPatch(
                    (us_to_x(t_cursor), row_y - 0.3),
                    us_to_x(slot_dur), 0.6,
                    boxstyle="round,pad=0.01",
                    facecolor=colors["D"], edgecolor="white", linewidth=0.5, alpha=0.8
                )
                ax.add_patch(rect)
                ax.text(us_to_x(t_cursor + slot_dur / 2), row_y, "DL Slot (D)",
                        ha="center", va="center", fontsize=8, color="white", fontweight="bold")
                t_cursor += slot_dur
            else:
                # Special slot: DL|GP|UL
                dl_end = t_cursor + dl_symbols * sym_dur
                gp_end = dl_end + gp_symbols * sym_dur
                ul_end = gp_end + ul_symbols * sym_dur

                for (t0, t1, col, lbl) in [
                    (t_cursor, dl_end, colors["S_dl"], f"DL ({dl_symbols}s)"),
                    (dl_end, gp_end, colors["S_gp"], f"GP ({gp_symbols}s\n{gp_dur:.0f}µs)"),
                    (gp_end, ul_end, colors["S_ul"], f"UL ({ul_symbols}s)"),
                ]:
                    rect = mpatches.FancyBboxPatch(
                        (us_to_x(t0), row_y - 0.3),
                        us_to_x(t1 - t0), 0.6,
                        boxstyle="round,pad=0.01",
                        facecolor=col, edgecolor="white", linewidth=0.5, alpha=0.8
                    )
                    ax.add_patch(rect)
                    ax.text(us_to_x((t0 + t1) / 2), row_y, lbl,
                            ha="center", va="center", fontsize=6.5, color="white")
                t_cursor = ul_end

        # Draw victim BS slot (middle)
        row_y_v = 0.0
        ax.text(-0.05, row_y_v, "Victim\nBS (UL rx)", ha="right", va="center",
                fontsize=9, fontweight="bold")

        # Victim slots align to same frame (perfectly sync'd apart from propagation delay)
        t_cursor = 0.0
        for slot_type in ["D", "S"]:
            if slot_type == "D":
                rect = mpatches.FancyBboxPatch(
                    (us_to_x(t_cursor), row_y_v - 0.3),
                    us_to_x(slot_dur), 0.6,
                    boxstyle="round,pad=0.01",
                    facecolor=colors["D"], edgecolor="white", linewidth=0.5, alpha=0.8
                )
                ax.add_patch(rect)
                ax.text(us_to_x(t_cursor + slot_dur / 2), row_y_v, "DL Slot (D)",
                        ha="center", va="center", fontsize=8, color="white", fontweight="bold")
                t_cursor += slot_dur
            else:
                dl_end = t_cursor + dl_symbols * sym_dur
                gp_end = dl_end + gp_symbols * sym_dur
                ul_end = gp_end + ul_symbols * sym_dur

                for (t0, t1, col, lbl) in [
                    (t_cursor, dl_end, colors["S_dl"], f"DL ({dl_symbols}s)"),
                    (dl_end, gp_end, colors["S_gp"], f"GP"),
                    (gp_end, ul_end, colors["S_ul"], f"UL rx"),
                ]:
                    rect = mpatches.FancyBboxPatch(
                        (us_to_x(t0), row_y_v - 0.3),
                        us_to_x(t1 - t0), 0.6,
                        boxstyle="round,pad=0.01",
                        facecolor=col, edgecolor="white", linewidth=0.5, alpha=0.8
                    )
                    ax.add_patch(rect)
                    ax.text(us_to_x((t0 + t1) / 2), row_y_v, lbl,
                            ha="center", va="center", fontsize=7, color="white")
                t_cursor = ul_end

        # Draw propagation delay arrows for example distances
        C = 2.998e8
        for i, dist_km in enumerate(example_distances_km):
            delay_us = dist_km * 1e3 / C * 1e6
            y_arrow = -0.8 - i * 0.85

            # Arrow from aggressor DL tx start → victim arrival
            # Aggressor DL starts at t=0, arrives at victim at t=delay_us
            gp_start_us = slot_dur + dl_symbols * sym_dur
            victim_ul_start_us = gp_start_us + gp_symbols * sym_dur

            # Source: just past aggressor slot start
            x_src = us_to_x(50.0)
            x_dst = us_to_x(50.0 + delay_us)

            exceeds = delay_us > gp_dur
            color = "#D7191C" if exceeds else "#2C7BB6"
            status = f"INTERFERES UL!" if exceeds else "Within GP"

            ax.annotate(
                "",
                xy=(x_dst, y_arrow + 0.15),
                xytext=(x_src, row_y - 0.3),
                arrowprops=dict(
                    arrowstyle="->",
                    color=color,
                    lw=1.5,
                    connectionstyle="arc3,rad=0.1",
                ),
            )
            ax.text(
                x_dst + 0.02,
                y_arrow,
                f"{dist_km:.0f} km: τ={delay_us:.0f} µs  [{status}]",
                fontsize=8,
                color=color,
                va="center",
            )

            # Draw vertical line at arrival on victim timeline
            if x_dst < ax.get_xlim()[1]:
                ax.axvline(x_dst, ymin=0.0, ymax=0.55,
                           color=color, ls=":", lw=1.0, alpha=0.5)

        ax.set_title(
            f"TDD Timing: How Ducting-Delayed Signals Interfere with UL Reception\n"
            f"Pattern: {tdd.pattern} | μ={tdd.mu} | GP = {tdd.guard_period_us:.0f} µs "
            f"({tdd.guard_period_symbols} symbols) | Max safe range: {tdd.max_tolerated_range_km:.0f} km",
            fontsize=11,
        )

        # Legend
        patches = [
            mpatches.Patch(color=colors["D"], label="DL (Downlink)"),
            mpatches.Patch(color=colors["S_gp"], label="Guard Period (GP)"),
            mpatches.Patch(color=colors["S_ul"], label="UL (Uplink)"),
            mpatches.Patch(color="#2C7BB6", label="Signal within GP (safe)"),
            mpatches.Patch(color="#D7191C", label="Signal exceeds GP (INTERFERENCE)"),
        ]
        ax.legend(handles=patches, loc="lower right", fontsize=8)

        path = os.path.join(self.output_dir, filename)
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        return path

    # ------------------------------------------------------------------
    # Text summary report
    # ------------------------------------------------------------------

    def write_summary_report(
        self,
        tdd: TDDFrameConfig,
        all_int_results: Dict[str, List[InterferenceResult]],
        all_tp_results: Dict[str, List[ThroughputResult]],
        key_distances_km: List[float],
        filename: str = "simulation_summary.txt",
    ) -> str:
        """Write a tabulated summary of key results to a text file."""
        lines = []
        lines.append("=" * 80)
        lines.append(" TDD ATMOSPHERIC DUCTING REMOTE INTERFERENCE SIMULATOR - SUMMARY")
        lines.append("=" * 80)
        lines.append("")
        lines.append(tdd.summary())
        lines.append("")
        lines.append("=" * 80)
        lines.append(" KEY RESULTS AT SELECTED DISTANCES")
        lines.append("=" * 80)

        header = (
            f"{'Distance':>10} | {'Duct Type':>20} | {'PL Normal':>10} | {'PL Duct':>8} | "
            f"{'Gain':>7} | {'Int.pwr':>8} | {'SINR eff':>9} | {'TP clean':>9} | "
            f"{'TP deg':>8} | {'Degrad.':>8}"
        )
        sep = "-" * len(header)
        lines.append(header)
        lines.append(sep)

        for dist_km in key_distances_km:
            for duct_label in all_int_results:
                int_results = all_int_results[duct_label]
                tp_results = all_tp_results[duct_label]

                # Find result closest to dist_km
                dists = [r.distance_km for r in int_results]
                if not dists:
                    continue
                idx = int(np.argmin(np.abs(np.array(dists) - dist_km)))
                ir = int_results[idx]
                tr = tp_results[idx]

                gp_flag = "*" if ir.gp_exceeded else " "
                row = (
                    f"{ir.distance_km:>9.0f}km | {duct_label:>20} | "
                    f"{ir.pl_normal_db:>9.1f}dB | {ir.pl_ducting_db:>7.1f}dB | "
                    f"{ir.ducting_gain_db:>+6.1f}dB | {ir.interference_power_dbm:>7.1f}dBm | "
                    f"{ir.effective_sinr_db:>8.1f}dB | {tr.throughput_clean_mbps:>8.2f}Mbps | "
                    f"{tr.throughput_degraded_mbps:>7.2f}Mbps | {tr.throughput_degradation_pct:>7.1f}%{gp_flag}"
                )
                lines.append(row)
            lines.append(sep)

        lines.append("")
        lines.append("* = Guard Period exceeded (remote interference active)")
        lines.append("")
        lines.append("=" * 80)
        lines.append(" GUARD PERIOD ANALYSIS")
        lines.append("=" * 80)
        lines.append(f"  Guard Period symbols  : {tdd.guard_period_symbols}")
        lines.append(f"  Guard Period duration : {tdd.guard_period_us:.2f} µs")
        lines.append(f"  Max tolerated range   : {tdd.max_tolerated_range_km:.1f} km")
        lines.append(f"  Any aggressor > {tdd.max_tolerated_range_km:.0f} km reachable via ducting")
        lines.append(f"  causes UL interference regardless of its own cell size.")
        lines.append("")
        lines.append("=" * 80)

        out_path = os.path.join(self.output_dir, filename)
        with open(out_path, "w") as f:
            f.write("\n".join(lines))
        return out_path

    # ------------------------------------------------------------------
    # Convenience setter (called by run_simulator before plot_path_loss)
    # ------------------------------------------------------------------

    def set_frequency_mhz(self, freq_mhz: float) -> None:
        self.channel_mhz = freq_mhz

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _duct_style(label: str) -> dict:
        styles = {
            "No Ducting":       {"ls": "-",  "lw": 2.5, "color": COLOURS["No Ducting"]},
            "Evaporation Duct": {"ls": "--", "lw": 2.0, "color": COLOURS["Evaporation Duct"]},
            "Surface Duct":     {"ls": "-.", "lw": 2.0, "color": COLOURS["Surface Duct"]},
            "Elevated Duct":    {"ls": ":",  "lw": 2.5, "color": COLOURS["Elevated Duct"]},
        }
        return styles.get(label, {"ls": "-", "lw": 1.5, "color": "gray"})

    @staticmethod
    def _add_ducting_gain_inset(
        ax: plt.Axes,
        distances_km: np.ndarray,
        pl_curves: Dict[str, np.ndarray],
    ) -> None:
        """Add a small inset showing the ducting gain (dB) vs distance."""
        if "No Ducting" not in pl_curves:
            return
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        axins = inset_axes(ax, width="30%", height="35%", loc="upper right",
                           borderpad=1.5)
        pl_norm = pl_curves["No Ducting"]
        for label, pl_duct in pl_curves.items():
            if label == "No Ducting":
                continue
            gain = pl_norm - pl_duct
            style = SimulationVisualizer._duct_style(label)
            axins.plot(distances_km, gain, label=label, **style)
        axins.axhline(0, color="black", ls="-", lw=0.8)
        axins.set_xlabel("km", fontsize=7)
        axins.set_ylabel("Gain (dB)", fontsize=7)
        axins.set_title("Ducting gain", fontsize=7)
        axins.tick_params(labelsize=6)
        axins.grid(True, alpha=0.3)
