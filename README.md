# Heavy Mining Fleet Reliability & Asset Management Analytics

**Multi-Asset Reliability Engineering: KPIs (MTTR/MTBF/Availability), Pareto ABC, Log-Log Jack-Knife Prioritization, Critical Spares Stocking, and Improvement Scenarios in Python**  
*Mechanical Engineering Portfolio — Universidad de Santiago de Chile (USACH)*

---

## Project Overview

This repository automates and consolidates reliability and maintenance engineering analyses across **three heavy mining equipment datasets**, moving from raw corrective maintenance logs to actionable asset-management decisions:

1. **Flagship Study — Fleet of 3 Caterpillar D10T Bulldozers (Minera Mantoverde):** 1-year fleet dataset (**756 failures**, **5,689.18 corrective downtime hours**, **1,041.60 PM hours**) analyzed across **13 functional subsystems** plus a deep-dive into **20 C27 ACERT engine failure modes**, including critical spares sizing and quantified availability scenarios.
2. **Component-Level Granularity — MT-65 Mining Haul Truck:** **46 corrective events** (**493.35 hours**) processed from raw event timestamps across **12 systems** and **32 individual components**, exposing acute single-event bottlenecks hidden at the system level.
3. **Cross-Fleet Benchmark — Caterpillar 390 F Hydraulic Excavator:** **181 failures** (**1,283.50 hours**) across **14 systems**, contrasting acute-dominated downtime against high-frequency chronic stops.

---

## Cross-Fleet Reliability Summary

| Asset / Scope | Events | Corrective Downtime | Mean MTTR | Mean Failures Limit | Primary Critical Focus (Jack-Knife) |
|---|---:|---:|---:|---:|---|
| **3 × CAT D10T Bulldozers** (13 subsystems) | 756 | 5,689.18 h | 7.53 h | 58.15 | **Acute & Chronic:** Cooling System (`SEN`, 844.5 h)<br>**Chronic >80%:** Hydraulics (`SHI`), Engine (`SMO`), Electrical (`SEL`) |
| **CAT D10T — C27 ACERT Engine** (20 modes) | 178 | 948.92 h | 5.33 h | 8.90 | **Acute & Chronic:** Low Power (292.7 h), Exhaust/Manifold (154.7 h), Starter (149.1 h)<br>**Chronic:** Saturated Air Filter (55 stops), Oil Top-Up (25 stops) |
| **MT-65 Mining Haul Truck** (32 components) | 46 | 493.35 h | 10.72 h | 1.44 | **Acute & Chronic:** Transmission Guard (45.0 h)<br>**Acute >75%:** Steering Cylinder (116.0 h) & Suspension (112.0 h = 46% combined) |
| **CAT 390 F Excavator** (14 systems) | 181 | 1,283.50 h | 7.09 h | 12.93 | **Acute (79% of downtime):** Hydraulic (272 h), Cooling (255 h), Traction (170 h), Greasing (136 h) |

---

## 1. Flagship Study: 3 × Caterpillar D10T Bulldozer Fleet

### Functional Architecture & Annual Downtime Map
![CAT D10T Functional Architecture and 13 Subsystems](./d10t_architecture_subsystems.png)

### Fleet Baseline KPIs (26,280 Calendar Hours/Year = 3 Units × 8,760 h)

| Key Performance Indicator (KPI) | Value | Operational Shift Equivalent (12 h Shifts) |
|---|---:|---|
| **Mean Time to Repair (MTTR)** | **7.53 h** | 0.63 mining shifts per unplanned failure |
| **Gross MTBF** (`TBF = 20,590.82 h`) | **27.24 h** | 2.27 shifts of continuous operation between failures |
| **Net Operational MTBF** (`TBF_net = 19,549.22 h`) | **25.86 h** | 2.15 shifts (discounting 1,041.60 h scheduled PM) |
| **Inherent Availability ($A$)** | **78.35%** | Corrective downtime unavailability $Q = 21.65\%$ |
| **Operational Availability ($A_{	ext{op}}$)** | **74.39%** | Including both corrective and scheduled PM downtime |

### Pareto ABC & Log-Log Jack-Knife Analysis (13 Subsystems)
Six Class-A subsystems account for **78.3%** of total corrective downtime (`SHI`, `SMO`, `SEN`, `SEL`, `AOP`, `SRO`). Crossing reliability (failure frequency) against maintainability (MTTR) isolates **Cooling System (`SEN`)** as the sole fleet-level **Acute & Chronic** bottleneck exceeding both the 80% (`384.8 h`) and 90% (`240.6 h`) iso-availability boundaries.

![CAT D10T Pareto ABC and Log-Log Jack-Knife](./fig1_d10t_pareto_jackknife.png)

---

## 2. C27 ACERT Engine Deep Dive & Availability Improvement Scenarios

Drilling into the highest-frequency subsystem (**Engine `SMO`**: 178 failures, 948.92 h) reveals two distinct engineering levers:
* **Preventing Chronic Shift Interruptions:** Saturated air filters (**55 unplanned stops** + 70 scheduled changes, linked to open-pit dust and premature filter blowing) and oil top-ups (**25 stops**) represent **44.9%** of engine interruptions and can be shifted to condition-based restriction checks during 12-hour shift handovers.
* **Compressing Acute/Chronic MTTR via Critical Spares:** Maintaining minimum monthly warehouse stock for **Cooling (`SEN`)**, **Low Power / Injection**, **Exhaust Manifold**, and **24V Starter Motors** reduces waiting-for-parts delays toward mean repair times.

![C27 ACERT Engine Jack-Knife and Fleet Availability Scenarios](./fig2_d10t_engine_and_scenarios.png)

| Evaluated Scenario | Stops Avoided | Downtime Saved | Remaining Failures | New MTTR | New MTBF | Inherent Availability ($A$) | Operational Availability ($A_{	ext{op}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **0. Base Case (Actual 2013)** | 0 | 0.0 h/yr | 756 | 7.53 h | 27.24 h | **78.35%** | **74.39%** |
| **1. Conservative (50% Impact)** | 40 | 344.7 h/yr | 716 | 7.46 h | 29.24 h | **79.66%** | **75.70%** |
| **2. Ideal / Upper Bound (100%)** | 80 | 689.4 h/yr | 676 | 7.40 h | 31.48 h | **80.97%** | **77.01%** |

### Critical Spares Warehouse Sizing (12 Priority Groups — 3-Unit Fleet)

Stocking rule: $	ext{Min Warehouse Stock} = \lceil 	ext{Annual Fleet Usage} / 12 ceil + 1	ext{ safety unit}$.

| Rank | Critical Spare Group (Subsystem) | Jack-Knife / Pareto Driver | Annual Fleet | Monthly Avg | Min. Monthly Stock |
|---:|---|---|---:|---:|---:|
| 1 | Hydraulic Hoses & Seal Kits (`SHI`) | Class A (#1 Hours) \| Chronic | 168 | 14.00 | **15 kits** |
| 2 | C27 Engine Air Filters (`SMO`: 55 corr. + 70 PM) | Class A (#1 Failures) \| Chronic | 125 | 10.42 | **12 sets** |
| 3 | 24V Alternators, Harnesses & Sensors (`SEL`) | Class A Fleet \| Chronic | 127 | 10.58 | **12 kits** |
| 4 | AMOCS Radiator Modules & Seals (`SEN`) | Class A Fleet \| Acute & Chronic | 67 | 5.58 | **7 kits** |
| 5 | Cutting Edges, End Bits & Ripper Tips (`GET`) | Class B Freq. \| Chronic | 65 | 5.42 | **7 sets** |
| 6 | Powertrain & Torque Converter Seal Kits (`STP`) | Class B Hours \| Acute | 37 | 3.08 | **5 kits** |
| 7 | Fuel Injectors / Injection Elements (`SMO`) | Class A Engine \| Acute & Chronic | 32 | 2.67 | **4 units** |
| 8 | Track Rollers, Shoes & Bolts (`SRO`) | Class A Hours \| Acute | 26 | 2.17 | **4 kits** |
| 9 | Exhaust Manifold & Gasket Kits (`SMO`) | Class A Engine \| Acute & Chronic | 22 | 1.83 | **3 kits** |
| 10 | Chassis Wear Plates, Pins & Trunnions (`SES`) | Class B Hours \| Acute | 18 | 1.50 | **3 kits** |
| 11 | 24V Electric Starter Motors (`SMO`) | Class A Engine \| Acute & Chronic | 16 | 1.33 | **3 units** |
| 12 | Major Structural / Turbo / Fuel Tank Spares (`AOP`/`SMO`) | Class A Hours \| Acute | 11 | 0.92 | **2 units** |

---

## 3. Maintenance Management Process (Input / Process / Output)

Maintenance policies are mapped directly to Jack-Knife quadrants and ABC classes—separating modular rotable swaps and PdM (Acute & Chronic), shift-level condition checks (Chronic), NDT/oil analysis + safety stock (Acute), and standard preventive intervals (Inert):

![Maintenance Workflow Input Process Output](./d10t_maintenance_flowchart.png)

---

## 4. Cross-Equipment Benchmark: MT-65 Haul Truck & CAT 390 F Excavator

* **MT-65 Mining Truck (Component Level):** Just **2 acute hydraulic failures**—Steering Cylinder (`116.0 h`) and Suspension (`112.0 h`)—account for **46%** of total fleet downtime, while Transmission Guard (`2 failures, 45.0 h`) is the sole Acute & Chronic component.
* **CAT 390 F Excavator (System Level):** Six acute systems (**Hydraulic, Cooling, Traction, Greasing, Electrical, Starting**) represent only **22%** of failure events yet drive **79%** of total downtime (`1,011.5 h` out of `1,283.5 h`).

![MT-65 Components and CAT 390 F Systems Jack-Knife Benchmark](./fig3_mt65_and_cat390f_comparison.png)

---

## Repository Contents & How to Run

### Run the Python Analytics Pipeline
```bash
pip install pandas numpy matplotlib
python mining_fleet_reliability.py
```

### Files Included
* **Analytics Script:** [`mining_fleet_reliability.py`](./mining_fleet_reliability.py) — Reusable Python engine computing KPIs, Pareto ABC, Jack-Knife coordinates, linear-regression iso-availability cutoffs, spares sizing, scenarios, and all three figures.
* **Clean Datasets (CSV):**
  * [`data_cat_d10t_fleet.csv`](./data_cat_d10t_fleet.csv) — 3 × CAT D10T annual failures & downtime (13 subsystems).
  * [`data_cat_d10t_engine_modes.csv`](./data_cat_d10t_engine_modes.csv) — C27 ACERT engine breakdown (20 failure modes).
  * [`data_mt65_events.csv`](./data_mt65_events.csv) — MT-65 raw corrective maintenance event log (46 events).
  * [`data_cat_390f_systems.csv`](./data_cat_390f_systems.csv) — CAT 390 F failure & downtime summary (14 systems).
* **Full Technical Reports (Spanish, USACH):**
  * [`Report_CAT_D10T_Reliability_PEP1.pdf`](./Report_CAT_D10T_Reliability_PEP1.pdf) — Complete 27-page Asset Management report (CAT D10T fleet).
  * [`Report_MT65_Pareto_JackKnife.pdf`](./Report_MT65_Pareto_JackKnife.pdf) — Complete 18-page Pareto & Jack-Knife component prioritization report (MT-65 truck).

---

## Author & Data Attribution

* **Author:** Cristopher Pavez Cortés — Civil Mechanical Engineering Student, **Universidad de Santiago de Chile (USACH)**.
* **Data Sources & Academic Transparency:**
  * CAT D10T fleet failure dataset (Minera Mantoverde, 2013): *Jara Cárdenas, A. (2014), "Estudio de mantenimiento basado en la confiabilidad acorde al sistema Asset Management aplicado a la flota de Bulldozer CAT D10T, Minera Anglo American Operación Mantoverde", Universidad del Bío-Bío.* Technical specifications referenced from *CAT / Finning Chile (2008)*.
  * MT-65 and CAT 390 F datasets: Academic reliability engineering exercises (*Gestión de Activos — DIMEC, USACH, 2026*).
  * All Python analytics, visualizations, scenario modeling, critical spares sizing, and architectural/workflow diagrams were developed individually by the author.
