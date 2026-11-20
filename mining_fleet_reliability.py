"""
Heavy Mining Fleet Reliability & Asset Management Analytics
===========================================================
Author: Cristopher Pavez Cortes (Mechanical Engineering — USACH)

Analyzes corrective maintenance failure databases across three heavy mining assets:
  1. Flagship Fleet: 3 x Caterpillar D10T Bulldozers (Minera Mantoverde, 1-year dataset:
     756 failures, 5,689.18 corrective downtime hours across 13 subsystems + 20 C27 ACERT
     engine failure modes). Includes fleet KPIs (MTTR, MTBF, Inherent & Operational
     Availability), Pareto ABC, log-log Jack-Knife diagrams with 80% / 90% iso-availability
     cuts, critical spares stocking, and availability improvement scenario modeling.
  2. Component-Level Study: MT-65 Mining Haul Truck (46 corrective events, 493.35 hours
     across 12 systems and 32 individual components).
  3. Cross-Fleet Benchmark: Caterpillar 390 F Hydraulic Excavator (181 failures, 1,283.50
     hours across 14 systems).

Data Attribution:
  - CAT D10T Fleet dataset: Jara Cardenas, A. (2014), Asset Management Reliability Study
    on CAT D10T Bulldozer Fleet, Minera Mantoverde (Universidad del Bio-Bio).
  - MT-65 & CAT 390 F datasets: Asset Management coursework datasets (DIMEC — USACH).

Usage:
    pip install pandas numpy matplotlib
    python mining_fleet_reliability.py
"""

import math
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch


# =============================================================================
# 1. REUSABLE RELIABILITY & JACK-KNIFE ANALYTICS ENGINE
# =============================================================================
def compute_pareto_jackknife(df: pd.DataFrame, label_col: str,
                             failures_col: str = "failures",
                             downtime_col: str = "downtime_hr",
                             abc_cuts=(0.80, 0.95)):
    """
    Computes Pareto ABC classification, MTTR, Jack-Knife quadrant limits,
    and linear-regression iso-availability cutoffs.
    """
    res = df.copy()
    res = res.sort_values(by=[downtime_col, failures_col], ascending=[False, False]).reset_index(drop=True)
    total_dt = res[downtime_col].sum()
    total_ff = res[failures_col].sum()
    n_items = len(res)

    res["cum_downtime_hr"] = res[downtime_col].cumsum()
    res["cum_pct"] = res["cum_downtime_hr"] / total_dt
    res["mttr_hr"] = res[downtime_col] / res[failures_col]

    # ABC classification (80-15-5 rule)
    a_cut, b_cut = abc_cuts
    abc = []
    for pct in res["cum_pct"]:
        if pct <= a_cut + 1e-9:
            abc.append("A")
        elif pct <= b_cut + 1e-9:
            abc.append("B")
        else:
            abc.append("C")
    res["abc_class"] = abc

    # Jack-Knife quadrant limits
    lim_mttr = total_dt / total_ff
    lim_ff = total_ff / n_items

    def classify_quadrant(row):
        high_ff = row[failures_col] > lim_ff
        high_mttr = row["mttr_hr"] > lim_mttr
        if high_ff and high_mttr:
            return "Acute & Chronic"
        if (not high_ff) and high_mttr:
            return "Acute"
        if high_ff and (not high_mttr):
            return "Chronic"
        return "Inert"

    res["quadrant"] = res.apply(classify_quadrant, axis=1)

    # Linear regression: cum_pct = m * downtime_hr + n (for iso-availability lines)
    x = res[downtime_col].to_numpy(dtype=float)
    y = res["cum_pct"].to_numpy(dtype=float)
    m, n = np.polyfit(x, y, 1)
    y_pred = m * x + n
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    meta = {
        "total_failures": int(total_ff),
        "total_downtime_hr": float(total_dt),
        "n_items": int(n_items),
        "lim_mttr": float(lim_mttr),
        "lim_ff": float(lim_ff),
        "reg_slope": float(m),
        "reg_intercept": float(n),
        "reg_r2": float(r2),
        "mean_cum_pct": float(np.mean(y)),
    }
    return res, meta


def iso_availability_cutoff(meta: dict, target_level: float) -> float:
    """Solves x = (D - n) / m for total downtime hours corresponding to level D."""
    return (target_level - meta["reg_intercept"]) / meta["reg_slope"]


def compute_d10t_fleet_kpis(total_failures: int, total_ttr: float,
                            n_units: int = 3, hours_per_unit: float = 8760.0,
                            pm_hours: float = 1041.60) -> dict:
    """Computes inherent and operational reliability KPIs for the 3-unit CAT D10T fleet."""
    calendar_hr = n_units * hours_per_unit
    tbf_gross = calendar_hr - total_ttr
    tbf_net = calendar_hr - total_ttr - pm_hours
    mttr = total_ttr / total_failures
    mtbf_gross = tbf_gross / total_failures
    mtbf_net = tbf_net / total_failures
    avail_inherent = mtbf_gross / (mtbf_gross + mttr)
    avail_net = mtbf_net / (mtbf_net + mttr)
    avail_operational = tbf_net / calendar_hr
    unavailability = 1.0 - avail_inherent

    return {
        "calendar_hr": calendar_hr,
        "total_failures": total_failures,
        "ttr_hr": total_ttr,
        "pm_hr": pm_hours,
        "tbf_gross_hr": tbf_gross,
        "tbf_net_hr": tbf_net,
        "mttr_hr": mttr,
        "mtbf_gross_hr": mtbf_gross,
        "mtbf_net_hr": mtbf_net,
        "avail_inherent_pct": avail_inherent * 100.0,
        "avail_net_pct": avail_net * 100.0,
        "avail_operational_pct": avail_operational * 100.0,
        "unavailability_pct": unavailability * 100.0,
    }


def evaluate_d10t_scenarios(d10t_sys_df: pd.DataFrame, d10t_eng_df: pd.DataFrame,
                            kpis_base: dict) -> pd.DataFrame:
    """
    Evaluates availability improvement scenarios for the 3-unit CAT D10T fleet:
      - Base (2013): Actual observed fleet performance.
      - Conservative (50%): 50% reduction in shift-preventable air-filter/oil stops (40/80)
        + 50% reduction in excess MTTR above system mean for critical Acute/Chronic modes.
      - Ideal / Upper Bound (100%): Full elimination of 80 air-filter/oil stops + MTTR of
        critical Acute/Chronic modes reduced to system mean.
    """
    fleet_lim_mttr = kpis_base["mttr_hr"]
    sen_row = d10t_sys_df.loc[d10t_sys_df["code"] == "SEN"].iloc[0]
    sen_excess = max(0.0, sen_row["downtime_hr"] - sen_row["failures"] * fleet_lim_mttr)

    eng_lim_mttr = d10t_eng_df["downtime_hr"].sum() / d10t_eng_df["failures"].sum()
    eng_excess = 0.0
    for mid in [2, 4, 5]:
        r = d10t_eng_df.loc[d10t_eng_df["id"] == mid].iloc[0]
        eng_excess += max(0.0, r["downtime_hr"] - r["failures"] * eng_lim_mttr)

    prev_rows = d10t_eng_df[d10t_eng_df["id"].isin([1, 3])]
    max_prev_stops = int(prev_rows["failures"].sum())
    max_prev_hrs = float(prev_rows["downtime_hr"].sum())
    max_stock_hrs = sen_excess + eng_excess

    rows = []
    for name, frac in [
        ("0. Base Case (2013)", 0.0),
        ("1. Conservative (50%)", 0.5),
        ("2. Ideal / Upper Bound", 1.0),
    ]:
        stops_saved = int(round(max_prev_stops * frac))
        hrs_prev = max_prev_hrs * frac
        hrs_stock = max_stock_hrs * frac
        hrs_saved = hrs_prev + hrs_stock

        new_ff = kpis_base["total_failures"] - stops_saved
        new_ttr = kpis_base["ttr_hr"] - hrs_saved
        new_tbf_gross = kpis_base["calendar_hr"] - new_ttr
        new_tbf_net = new_tbf_gross - kpis_base["pm_hr"]

        new_mttr = new_ttr / new_ff
        new_mtbf = new_tbf_gross / new_ff
        new_a = (new_mtbf / (new_mtbf + new_mttr)) * 100.0
        new_aop = (new_tbf_net / kpis_base["calendar_hr"]) * 100.0

        rows.append({
            "scenario": name,
            "stops_avoided": stops_saved,
            "hrs_saved_prev": round(hrs_prev, 2),
            "hrs_saved_stock": round(hrs_stock, 2),
            "hrs_saved_total": round(hrs_saved, 2),
            "failures": new_ff,
            "ttr_hr": round(new_ttr, 2),
            "mttr_hr": round(new_mttr, 2),
            "mtbf_hr": round(new_mtbf, 2),
            "avail_inherent_pct": round(new_a, 2),
            "avail_operational_pct": round(new_aop, 2),
        })
    return pd.DataFrame(rows)


def compute_critical_spares(n_units: int = 3) -> pd.DataFrame:
    """Computes minimum monthly warehouse stock (ceil(annual/12) + 1 safety unit) for 12 critical groups."""
    groups = [
        (1, "Hydraulic Hoses & Seal Kits (SHI)", "Class A (#1 Hrs) | Chronic", 168),
        (2, "C27 Engine Air Filters (SMO: 55 corr. + 70 PM)", "Class A (#1 Fail.) | Chronic", 125),
        (3, "24V Alternators, Harnesses & Sensors (SEL)", "Class A Fleet | Chronic", 127),
        (4, "AMOCS Radiator Modules & Seals (SEN)", "Class A Fleet | Acute & Chronic", 67),
        (5, "GET Cutting Edges, End Bits & Ripper Tips (GET)", "Class B Freq. | Chronic", 65),
        (6, "Powertrain & Torque Converter Seal Kits (STP)", "Class B Hrs | Acute", 37),
        (7, "Fuel Injectors / Injection Elements (SMO)", "Class A Engine | Acute & Chronic", 32),
        (8, "Track Rollers, Shoes & Bolts (SRO)", "Class A Hrs | Acute", 26),
        (9, "Exhaust Manifold & Gasket Kits (SMO)", "Class A Engine | Acute & Chronic", 22),
        (10, "Chassis Wear Plates, Pins & Trunnions (SES)", "Class B Hrs | Acute", 18),
        (11, "24V Electric Starter Motors (SMO)", "Class A Engine | Acute & Chronic", 16),
        (12, "Major Structural / Turbo / Tank Spares (AOP/SMO)", "Class A Hrs | Acute", 11),
    ]
    records = []
    for idx, name, crit, annual_fleet in groups:
        monthly_avg = annual_fleet / 12.0
        records.append({
            "rank": idx,
            "spare_group": name,
            "criticality": crit,
            "annual_fleet": annual_fleet,
            "annual_per_unit": round(annual_fleet / n_units, 2),
            "monthly_avg": round(monthly_avg, 2),
            "min_warehouse_stock": math.ceil(monthly_avg) + 1,
        })
    return pd.DataFrame(records)


# =============================================================================
# 2. PUBLICATION-GRADE VISUALIZATION FUNCTIONS
# =============================================================================
QUAD_COLORS = {
    "Acute & Chronic": "#C0392B",
    "Acute": "#D35400",
    "Chronic": "#2980B9",
    "Inert": "#7F8C8D",
}

ABC_COLORS = {
    "A": "#1F4E79",
    "B": "#5B9BD5",
    "C": "#B4C7E7",
}


def plot_jackknife_ax(ax, df: pd.DataFrame, meta: dict, label_col: str,
                      title: str, iso_lines: list, xlim: tuple, ylim: tuple,
                      label_offsets: dict = None, custom_xticks=None,
                      inert_badge_pos=(0.03, 0.04)):
    """Renders a clean log-log Jack-Knife diagram with external bottom legend (zero overlap)."""
    label_offsets = label_offsets or {}

    ax.axvspan(meta["lim_ff"], xlim[1], ymin=0, ymax=1, color="#FDF2E9", alpha=0.20, zorder=0)
    ax.axhspan(meta["lim_mttr"], ylim[1], xmin=0, xmax=1, color="#FDEDEC", alpha=0.20, zorder=0)

    ax.axhline(meta["lim_mttr"], color="#B03A2E", lw=1.4, ls="-", zorder=2,
               label=f"Mean MTTR ({meta['lim_mttr']:.2f} h)")
    ax.axvline(meta["lim_ff"], color="#5B2C6F", lw=1.4, ls="-", zorder=2,
               label=f"Mean Failures ({meta['lim_ff']:.2f})")

    x_grid = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 200)
    for lbl, c_val, color, ls in iso_lines:
        if c_val > 0:
            ax.plot(x_grid, c_val / x_grid, color=color, lw=1.5, ls=ls, zorder=2,
                    label=f"{lbl} ({c_val:.1f} h)")

    for quad, color in QUAD_COLORS.items():
        sub = df[df["quadrant"] == quad]
        if not sub.empty:
            ax.scatter(sub["failures"], sub["mttr_hr"], s=58, color=color,
                       edgecolors="white", linewidth=0.8, zorder=4, label=quad)

    for _, row in df.iterrows():
        key = str(row[label_col])
        if not key:
            continue
        dx, dy = label_offsets.get(key, (5, 4))
        ax.annotate(
            key,
            xy=(row["failures"], row["mttr_hr"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if row["quadrant"] == "Acute & Chronic" else "normal",
            color="#1C2833",
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    if custom_xticks is not None:
        ax.set_xticks(custom_xticks)
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, which="major", linestyle=":", alpha=0.55)
    ax.grid(True, which="minor", linestyle=":", alpha=0.20)
    ax.set_xlabel("Number of Failures [#] (Log Scale)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Mean Time to Repair — MTTR [h] (Log Scale)", fontsize=9.5, fontweight="bold")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)

    badge_kw = dict(fontsize=7.4, fontweight="bold", alpha=0.88,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#BDC3C7", lw=0.7))
    ax.text(0.03, 0.96, "ACUTE\n(Low Freq, High MTTR)", transform=ax.transAxes,
            va="top", ha="left", color="#D35400", **badge_kw)
    ax.text(0.97, 0.96, "ACUTE & CHRONIC\n(Critical Priority)", transform=ax.transAxes,
            va="top", ha="right", color="#C0392B", **badge_kw)
    ax.text(inert_badge_pos[0], inert_badge_pos[1], "INERT\n(Low Impact)", transform=ax.transAxes,
            va="bottom", ha="left", color="#5D6D7E", **badge_kw)
    ax.text(0.97, 0.04, "CHRONIC\n(High Freq, Low MTTR)", transform=ax.transAxes,
            va="bottom", ha="right", color="#2980B9", **badge_kw)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=7.6,
              framealpha=0.95, ncol=3, columnspacing=1.0, handletextpad=0.5)


def generate_fig1_d10t_fleet(df_sys: pd.DataFrame, meta_sys: dict, out_path: str):
    """Figure 1: 2-panel Pareto ABC + Log-Log Jack-Knife for 3x CAT D10T Bulldozers."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Pareto ABC by Downtime Hours
    x_pos = np.arange(len(df_sys))
    bar_colors = [ABC_COLORS[c] for c in df_sys["abc_class"]]
    bars = ax1.bar(x_pos, df_sys["downtime_hr"], color=bar_colors, edgecolor="#1B2631", linewidth=0.5, zorder=3)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(df_sys["code"], fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Corrective Downtime [hours/year]", fontsize=9.5, fontweight="bold", color="#1F4E79")
    ax1.set_xlabel("CAT D10T Functional Subsystems", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 1380)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

    for bar, val in zip(bars, df_sys["downtime_hr"]):
        if val >= 200:
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 22, f"{val:.0f}",
                     ha="center", va="bottom", fontsize=7.6, color="#1C2833")

    ax1_r = ax1.twinx()
    ax1_r.plot(x_pos, df_sys["cum_pct"] * 100.0, color="#C0392B", marker="o",
               markersize=4.8, lw=2.0, zorder=4, label="Cumulative %")
    ax1_r.axhline(80.0, color="#27AE60", ls="--", lw=1.2, alpha=0.85, label="Class A Cutoff (80%)")
    ax1_r.axhline(95.0, color="#F39C12", ls=":", lw=1.2, alpha=0.85, label="Class B Cutoff (95%)")
    ax1_r.set_ylabel("Cumulative Downtime [%]", fontsize=9.5, fontweight="bold", color="#C0392B")
    ax1_r.set_ylim(0, 112)

    handles = [
        Patch(facecolor=ABC_COLORS["A"], edgecolor="#1B2631", label="Class A (<=80%: 6 systems, 78.3%)"),
        Patch(facecolor=ABC_COLORS["B"], edgecolor="#1B2631", label="Class B (80-95%: 3 systems)"),
        Patch(facecolor=ABC_COLORS["C"], edgecolor="#1B2631", label="Class C (>95%: 4 systems)"),
    ]
    h_r, _ = ax1_r.get_legend_handles_labels()
    ax1.legend(handles=handles + h_r, loc="upper center", bbox_to_anchor=(0.5, -0.15),
               fontsize=7.6, framealpha=0.95, ncol=2)
    ax1.set_title("A) Pareto ABC Analysis by Downtime\n(3x CAT D10T — 5,689.2 h / 756 Failures)",
                  fontsize=10.5, fontweight="bold", pad=10)

    # Panel B: Jack-Knife Log-Log
    c80 = iso_availability_cutoff(meta_sys, 0.80)
    c90 = iso_availability_cutoff(meta_sys, 0.90)
    offsets = {
        "SEN": (7, 4),
        "SHI": (-12, 8),
        "SMO": (7, -6),
        "SEL": (-10, -13),
        "GET": (7, -8),
        "AOP": (7, 3),
        "SES": (7, 3),
        "SRO": (7, 3),
        "STP": (7, 3),
        "SCA": (-24, -10),
        "SAC": (7, -4),
        "SLU": (7, 3),
        "SFR": (7, 3),
    }
    plot_jackknife_ax(
        ax2, df_sys, meta_sys, label_col="code",
        title="B) Log-Log Jack-Knife Diagram (13 Subsystems)\nWith 80% & 90% Iso-Availability Lines",
        iso_lines=[
            ("80% Iso-Line", c80, "#27AE60", "--"),
            ("90% Iso-Line", c90, "#C0392B", "--"),
        ],
        xlim=(0.75, 450), ylim=(0.3, 130),
        label_offsets=offsets,
        inert_badge_pos=(0.03, 0.04),
    )

    fig.suptitle("Flagship Study: Heavy Mining Fleet Reliability — 3x Caterpillar D10T Bulldozers (Minera Mantoverde)",
                 fontsize=12.2, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_fig2_engine_and_scenarios(df_eng: pd.DataFrame, meta_eng: dict,
                                       df_scen: pd.DataFrame, out_path: str):
    """Figure 2: C27 ACERT Engine 20 Failure Modes Jack-Knife + Availability Improvement Scenarios."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.8), gridspec_kw={"width_ratios": [1.22, 0.95]})

    c80 = iso_availability_cutoff(meta_eng, 0.80)
    c90 = iso_availability_cutoff(meta_eng, 0.90)

    short_labels = {
        1: "1: Air Filter (55)",
        2: "2: Low Power (32)",
        3: "3: Oil Top-Up (25)",
        4: "4: Exhaust/Manif. (22)",
        5: "5: Starter (16)",
        6: "6: Fuel Leak (7)",
        7: "7: High Temp (4)",
        8: "8: Shutdown",
        9: "9: ECM Code",
        10: "10: Fuel Tank",
        18: "18: Turbo",
        17: "17: Dust",
        12: "12: Smoke",
        16: "16: Alt.",
        13: "13",
        15: "15",
        14: "14",
        20: "20",
        19: "19",
        11: "11: Water Sep.",
    }
    df_plot = df_eng.copy()
    df_plot["short_lbl"] = df_plot["id"].map(short_labels)
    df_plot["mttr_hr"] = df_plot["mttr_hr"].clip(lower=0.14)

    offsets = {
        "2: Low Power (32)": (6, 8),
        "4: Exhaust/Manif. (22)": (-10, -15),
        "5: Starter (16)": (-32, 11),
        "3: Oil Top-Up (25)": (-42, -15),
        "1: Air Filter (55)": (-52, -15),
        "6: Fuel Leak (7)": (-44, 8),
        "7: High Temp (4)": (6, 4),
        "8: Shutdown": (6, -3),
        "9: ECM Code": (6, 4),
        "10: Fuel Tank": (6, -3),
        "18: Turbo": (6, 2),
        "17: Dust": (6, 4),
        "12: Smoke": (6, -5),
        "16: Alt.": (6, -5),
        "13": (6, 1),
        "15": (6, 2),
        "14": (16, -2),
        "20": (6, -2),
        "19": (6, -8),
        "11: Water Sep.": (6, -3),
    }
    plot_jackknife_ax(
        ax1, df_plot, meta_eng, label_col="short_lbl",
        title="A) CAT C27 ACERT Engine — 20 Failure Modes Jack-Knife\n(178 Failures | 948.9 h Downtime)",
        iso_lines=[
            ("80% Iso-Line", c80, "#27AE60", "--"),
            ("90% Iso-Line", c90, "#C0392B", "--"),
        ],
        xlim=(0.78, 130), ylim=(0.07, 135),
        label_offsets=offsets,
        inert_badge_pos=(0.24, 0.04),
    )

    # Panel B: Availability Improvement Scenarios
    x = np.arange(len(df_scen))
    width = 0.34
    bars_a = ax2.bar(x - width / 2, df_scen["avail_inherent_pct"], width,
                     color="#1F4E79", edgecolor="#1B2631", label="Inherent Availability (A)")
    bars_aop = ax2.bar(x + width / 2, df_scen["avail_operational_pct"], width,
                       color="#2E86C1", edgecolor="#1B2631", label="Operational Availability (A_op)")

    ax2.axhline(80.0, color="#27AE60", ls="--", lw=1.4, label="80% Target Availability")
    ax2.set_ylim(70, 84.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Base Case\n(2013 Actual)", "Conservative\n(50% Impact)", "Ideal Bound\n(100% Impact)"],
                        fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("Fleet Availability [%]", fontsize=9.5, fontweight="bold")
    ax2.set_title("B) Simulated Fleet Availability Scenarios\n(Shift Controls + Critical Spares Stocking)",
                  fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    for b in list(bars_a) + list(bars_aop):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.25, f"{h:.2f}%",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1C2833")

    for i, row in df_scen.iterrows():
        if row["hrs_saved_total"] > 0:
            ax2.text(i, 71.0,
                     f"-{row['hrs_saved_total']:.1f} h/yr\n(-{row['stops_avoided']} stops)",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold",
                     color="#1E8449",
                     bbox=dict(boxstyle="round,pad=0.25", fc="#EAFAF1", ec="#27AE60", lw=0.8))
        else:
            ax2.text(i, 71.0,
                     f"5,689.2 h TTR\nMTBF: {row['mtbf_hr']:.1f} h",
                     ha="center", va="bottom", fontsize=8.0, color="#566573",
                     bbox=dict(boxstyle="round,pad=0.25", fc="#F4F6F7", ec="#BDC3C7", lw=0.8))

    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8.0, framealpha=0.95, ncol=2)
    fig.suptitle("CAT D10T Deep Dive: C27 ACERT Engine Failure Modes & Quantified Maintenance Impact",
                 fontsize=12.2, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_fig3_mt65_and_390f(df_mt65_comp: pd.DataFrame, meta_mt65: dict,
                                df_390f: pd.DataFrame, meta_390f: dict, out_path: str):
    """Figure 3: Cross-Asset Comparison — MT-65 Truck Components vs. CAT 390 F Excavator Systems."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.8))

    # Panel A: MT-65 Top Components Jack-Knife
    c75_mt = iso_availability_cutoff(meta_mt65, 0.75)
    cavg_mt = iso_availability_cutoff(meta_mt65, meta_mt65["mean_cum_pct"])

    top_map = {
        "Hidráulico - Cilindro de dirección": "Hyd: Steering Cyl. (116h)",
        "Hidráulico - Suspensión": "Hyd: Suspension (112h)",
        "Estructura - Protección de transmisión": "Struct: Trans. Guard (45h)",
        "Motor - Refrigerante": "Eng: Coolant (3x, 20h)",
        "Eléctrico - Corte eléctrico": "Elec: Power Cut (2x, 18h)",
        "Neumáticos - Llanta doblada": "Tires: Bent Rim (16.5h)",
        "Neumáticos - Neumático pinchado": "Tires: Puncture (3x)",
        "Hidráulico - Ducto de suspensión": "Hyd: Susp. Hose (15h)",
        "Cabina - A/C": "Cab: A/C (3x)",
        "Motor - Radiador": "Eng: Radiator (4x)",
        "Cabina - Asiento": "Cab: Seat (2x)",
        "Motor - Fuga de aceite motor": "Eng: Oil Leak (2x)",
        "Transmisión - PTO": "Trans: PTO (2x)",
    }
    df_mt_plot = df_mt65_comp.copy()
    df_mt_plot["lbl"] = df_mt_plot["system_component_es"].map(lambda s: top_map.get(s, ""))

    mt_offsets = {
        "Hyd: Steering Cyl. (116h)": (7, 5),
        "Hyd: Suspension (112h)": (7, -9),
        "Struct: Trans. Guard (45h)": (7, 4),
        "Eng: Coolant (3x, 20h)": (7, 4),
        "Elec: Power Cut (2x, 18h)": (7, -3),
        "Tires: Bent Rim (16.5h)": (7, 6),
        "Hyd: Susp. Hose (15h)": (7, -6),
        "Tires: Puncture (3x)": (7, 2),
        "Cab: A/C (3x)": (7, -10),
        "Eng: Radiator (4x)": (-28, 9),
        "Cab: Seat (2x)": (7, -3),
        "Eng: Oil Leak (2x)": (7, -3),
        "Trans: PTO (2x)": (7, -3),
    }
    plot_jackknife_ax(
        ax1, df_mt_plot, meta_mt65, label_col="lbl",
        title="A) MT-65 Mining Truck — 32 Components Jack-Knife\n(46 Failures | 493.4 h Downtime)",
        iso_lines=[
            ("75% Iso-Line", c75_mt, "#27AE60", "--"),
            (f"Mean ({meta_mt65['mean_cum_pct']*100:.0f}%)", cavg_mt, "#C0392B", "--"),
        ],
        xlim=(0.85, 7.5), ylim=(0.18, 360),
        label_offsets=mt_offsets,
        custom_xticks=[1, 2, 3, 4, 5, 6, 7],
        inert_badge_pos=(0.24, 0.04),
    )

    # Panel B: CAT 390 F Excavator Systems Jack-Knife
    c80_390 = iso_availability_cutoff(meta_390f, 0.80)
    offsets_390 = {
        "Traction": (7, 3),
        "Hydraulic": (7, 4),
        "Greasing": (-16, -13),
        "Cooling": (7, -2),
        "Electrical": (7, 4),
        "Starting": (7, 4),
        "Control": (-14, 7),
        "Lubrication": (7, 4),
        "Structural": (7, 3),
        "Engine": (7, 3),
        "Implements": (-58, 7),
        "Lighting": (7, 4),
        "Others": (7, 4),
        "ECM": (7, -7),
    }
    plot_jackknife_ax(
        ax2, df_390f, meta_390f, label_col="system_en",
        title="B) CAT 390 F Excavator — 14 Systems Jack-Knife\n(181 Failures | 1,283.5 h Downtime)",
        iso_lines=[
            ("80% Iso-Line", c80_390, "#27AE60", "--"),
        ],
        xlim=(1.0, 95), ylim=(0.75, 115),
        label_offsets=offsets_390,
        inert_badge_pos=(0.03, 0.04),
    )

    fig.suptitle("Cross-Equipment Reliability Benchmark: Haul Truck (Component Level) vs. Hydraulic Excavator (System Level)",
                 fontsize=12.0, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 3. MAIN EXECUTION PIPELINE
# =============================================================================
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    df_d10t_sys_raw = pd.read_csv(os.path.join(base_dir, "data_cat_d10t_fleet.csv"))
    df_d10t_eng_raw = pd.read_csv(os.path.join(base_dir, "data_cat_d10t_engine_modes.csv"))
    df_mt65_events = pd.read_csv(os.path.join(base_dir, "data_mt65_events.csv"))
    df_390f_raw = pd.read_csv(os.path.join(base_dir, "data_cat_390f_systems.csv"))

    # 1. CAT D10T Fleet Analysis
    df_d10t_sys, meta_d10t_sys = compute_pareto_jackknife(df_d10t_sys_raw, label_col="code")
    df_d10t_eng, meta_d10t_eng = compute_pareto_jackknife(df_d10t_eng_raw, label_col="failure_mode_en")
    kpis_d10t = compute_d10t_fleet_kpis(meta_d10t_sys["total_failures"], meta_d10t_sys["total_downtime_hr"])
    df_scenarios = evaluate_d10t_scenarios(df_d10t_sys, df_d10t_eng, kpis_d10t)
    df_spares = compute_critical_spares(n_units=3)

    # 2. MT-65 Component-Level Aggregation & Analysis
    df_mt65_comp_raw = (
        df_mt65_events.groupby("system_component_es", as_index=False)
        .agg(failures=("downtime_hr", "count"), downtime_hr=("downtime_hr", "sum"))
    )
    df_mt65_comp, meta_mt65_comp = compute_pareto_jackknife(df_mt65_comp_raw, label_col="system_component_es")

    # 3. CAT 390 F Excavator Analysis
    df_390f, meta_390f = compute_pareto_jackknife(df_390f_raw, label_col="system_en")

    print("=" * 72)
    print("1. CAT D10T FLEET (3 BULLDOZERS — MINERA MANTOVERDE)")
    print("=" * 72)
    print(f"  Total Failures / Corrective TTR : {kpis_d10t['total_failures']} / {kpis_d10t['ttr_hr']:.2f} h")
    print(f"  MTTR / MTBF (Gross) / MTBF (Net): {kpis_d10t['mttr_hr']:.2f} h / {kpis_d10t['mtbf_gross_hr']:.2f} h / {kpis_d10t['mtbf_net_hr']:.2f} h")
    print(f"  Inherent A / Operational A_op   : {kpis_d10t['avail_inherent_pct']:.2f}% / {kpis_d10t['avail_operational_pct']:.2f}%")
    print(f"  Jack-Knife Cutoffs (80% / 90%)  : {iso_availability_cutoff(meta_d10t_sys, 0.80):.2f} h / {iso_availability_cutoff(meta_d10t_sys, 0.90):.2f} h")
    print("\nImprovement Scenarios:")
    print(df_scenarios[["scenario", "stops_avoided", "hrs_saved_total", "mttr_hr", "mtbf_hr", "avail_inherent_pct", "avail_operational_pct"]].to_string(index=False))

    print("\n" + "=" * 72)
    print("2. MT-65 MINING TRUCK (32 COMPONENTS) & CAT 390 F EXCAVATOR (14 SYSTEMS)")
    print("=" * 72)
    print(f"  MT-65  : {meta_mt65_comp['total_failures']} failures | {meta_mt65_comp['total_downtime_hr']:.2f} h | LIM MTTR={meta_mt65_comp['lim_mttr']:.2f} h | LIM FF={meta_mt65_comp['lim_ff']:.2f}")
    print(f"  CAT 390F: {meta_390f['total_failures']} failures | {meta_390f['total_downtime_hr']:.2f} h | LIM MTTR={meta_390f['lim_mttr']:.2f} h | LIM FF={meta_390f['lim_ff']:.2f} | 80% Cut={iso_availability_cutoff(meta_390f, 0.80):.2f} h")

    generate_fig1_d10t_fleet(df_d10t_sys, meta_d10t_sys, os.path.join(base_dir, "fig1_d10t_pareto_jackknife.png"))
    generate_fig2_engine_and_scenarios(df_d10t_eng, meta_d10t_eng, df_scenarios, os.path.join(base_dir, "fig2_d10t_engine_and_scenarios.png"))
    generate_fig3_mt65_and_390f(df_mt65_comp, meta_mt65_comp, df_390f, meta_390f, os.path.join(base_dir, "fig3_mt65_and_cat390f_comparison.png"))
    print("\nAll figures generated cleanly.")


if __name__ == "__main__":
    main()
