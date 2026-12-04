import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ==============================================================================
# ANALISIS DE CONFIABILIDAD Y GESTION DE ACTIVOS — FLOTAS MINERAS
# Autor: Cristopher Pavez Cortes (Ingenieria Civil en Mecanica, USACH)
# ==============================================================================
#
# Que hace este programa:
# Analiza 3 bases de datos reales de mantenimiento correctivo en equipos mineros:
#   1. Flota principal: 3 Bulldozers Caterpillar D10T (Minera Mantoverde)
#      - 13 subsistemas de flota (756 fallas, 5.689,18 h de detencion anual)
#      - 20 modos de falla del Motor C27 ACERT (178 fallas, 948,92 h)
#      - KPIs (MTTR, MTBF, Disponibilidad Inherente y Operacional),
#        stock minimo de repuestos criticos y escenarios de mejora.
#   2. Nivel de componentes: Camion Minero MT-65 (46 eventos -> 32 componentes)
#   3. Comparativa entre flotas: Excavadora CAT 390 F (14 sistemas, 181 fallas)
#
# Para cada caso calcula:
#   - Tabla de Pareto ABC (regla 80% / 95% segun horas de parada)
#   - Limites de cuadrantes Jack-Knife (LIM MTTR y LIM FALLA)
#   - Regresion lineal (Horas vs % Acumulado) para las rectas de iso-disponibilidad
#   - Tres figuras comparativas listas para reporte/portafolio.
# ==============================================================================


# ==============================================================================
# 1. DATOS GLOBALES Y CARGA DE BASES DE DATOS (CSV)
# ==============================================================================

# --- Parametros operacionales de la flota de 3 Bulldozers CAT D10T ---
n_equipos_d10t = 3              # Cantidad de bulldozers en la flota
horas_anio_equipo = 8760.0      # 365 dias x 24 horas/dia [h/equipo]
horas_pm_flota = 1041.60        # Horas anuales de mantenimiento preventivo (PM)

# --- Cortes estandar de clasificacion Pareto ABC ---
corte_clase_A = 0.80            # Hasta 80% del tiempo acumulado -> Clase A
corte_clase_B = 0.95            # Entre 80% y 95% -> Clase B (sobre 95% -> C)

# --- Carga de las 4 tablas CSV desde la misma carpeta del script ---
df_d10t_sistemas_raw = pd.read_csv("data_cat_d10t_fleet.csv")
df_d10t_motor_raw    = pd.read_csv("data_cat_d10t_engine_modes.csv")
df_mt65_eventos      = pd.read_csv("data_mt65_events.csv")
df_390f_sistemas_raw = pd.read_csv("data_cat_390f_systems.csv")


# ==============================================================================
# 2. FUNCIONES DE CALCULO PASO A PASO (MATEMATICA Y CONFIABILIDAD)
# ==============================================================================

def regresion_lineal(lista_x, lista_y):
    """
    Calcula la recta de minimos cuadrados y = m*x + n y el coeficiente R^2
    usando las formulas clasicas de sumatorias (igual que la linea de tendencia
    lineal de Excel).

    En este analisis:
      - x = Horas de parada de cada sistema o componente
      - y = Porcentaje acumulado de Pareto (entre 0 y 1)
    """
    N = len(lista_x)
    suma_x = 0.0
    suma_y = 0.0
    suma_xy = 0.0
    suma_x2 = 0.0

    for i in range(N):
        x = float(lista_x[i])
        y = float(lista_y[i])
        suma_x = suma_x + x
        suma_y = suma_y + y
        suma_xy = suma_xy + x * y
        suma_x2 = suma_x2 + x * x

    # Pendiente (m) e intercepto (n)
    m = (N * suma_xy - suma_x * suma_y) / (N * suma_x2 - suma_x * suma_x)
    n = (suma_y - m * suma_x) / N

    # Coeficiente de determinacion R^2
    y_prom = suma_y / N
    ss_res = 0.0
    ss_tot = 0.0
    for i in range(N):
        y_real = float(lista_y[i])
        y_est = m * float(lista_x[i]) + n
        ss_res = ss_res + (y_real - y_est) ** 2
        ss_tot = ss_tot + (y_real - y_prom) ** 2

    if ss_tot > 0:
        r2 = 1.0 - (ss_res / ss_tot)
    else:
        r2 = 0.0

    return m, n, r2, y_prom


def calcular_corte_disponibilidad(m, n, nivel_objetivo):
    """
    Despeja las horas limite x desde la recta y = m*x + n para una cota D:
        x = (D - n) / m

    En el grafico log-log de Jack-Knife, todos los puntos con el mismo total
    de horas (Fallas * MTTR = x) forman una diagonal recta decreciente.
    """
    return (nivel_objetivo - n) / m


def calcular_pareto_y_jackknife(tabla_entrada, col_fallas="failures", col_horas="downtime_hr"):
    """
    Recibe una tabla con columnas de fallas y horas de parada, y realiza
    todo el analisis de Pareto ABC y Jack-Knife paso a paso:
      1. Ordena de mayor a menor segun horas de parada.
      2. Calcula acumulado en horas, porcentaje acumulado, MTTR y clase A/B/C.
      3. Calcula los limites de cuadrante (LIM_MTTR y LIM_FALLA).
      4. Clasifica cada fila en su cuadrante de Jack-Knife.
      5. Ajusta la regresion lineal (Horas vs % Acumulado).
    """
    # Paso 1: copiar tabla y ordenar de mayor a menor tiempo de detencion
    tabla = tabla_entrada.copy()
    tabla = tabla.sort_values(by=[col_horas, col_fallas], ascending=[False, False])
    tabla = tabla.reset_index(drop=True)

    # Extraer listas simples para operar paso a paso
    lista_fallas = list(tabla[col_fallas])
    lista_horas = list(tabla[col_horas])
    n_elementos = len(lista_horas)

    total_fallas = sum(lista_fallas)
    total_horas = sum(lista_horas)

    # Paso 2: calcular acumulado, porcentaje acumulado, MTTR y Clase ABC
    lista_acum_horas = []
    lista_acum_pct = []
    lista_mttr = []
    lista_clase_abc = []

    acumulado = 0.0
    for i in range(n_elementos):
        horas_i = float(lista_horas[i])
        fallas_i = float(lista_fallas[i])

        acumulado = acumulado + horas_i
        pct_i = acumulado / total_horas
        mttr_i = horas_i / fallas_i

        # Regla ABC (80% - 15% - 5%) con pequena tolerancia numerica
        if pct_i <= corte_clase_A + 1e-9:
            clase = "A"
        elif pct_i <= corte_clase_B + 1e-9:
            clase = "B"
        else:
            clase = "C"

        lista_acum_horas.append(acumulado)
        lista_acum_pct.append(pct_i)
        lista_mttr.append(mttr_i)
        lista_clase_abc.append(clase)

    # Paso 3: calcular limites promedio del diagrama de Jack-Knife
    lim_mttr = total_horas / total_fallas      # Promedio ponderado de duracion [h/falla]
    lim_fallas = total_fallas / n_elementos    # Promedio de fallas por subsistema [#]

    # Paso 4: clasificar cada fila en su cuadrante de Jack-Knife
    lista_cuadrante = []
    for i in range(n_elementos):
        alta_frecuencia = lista_fallas[i] > lim_fallas
        alto_mttr = lista_mttr[i] > lim_mttr

        if alta_frecuencia and alto_mttr:
            cuadrante = "Acute & Chronic"      # Aguda y Cronica (prioridad critica)
        elif (not alta_frecuencia) and alto_mttr:
            cuadrante = "Acute"                # Aguda (pocas fallas, muy largas)
        elif alta_frecuencia and (not alto_mttr):
            cuadrante = "Chronic"              # Cronica (muchas fallas, cortas)
        else:
            cuadrante = "Inert"                # Inerte (bajo impacto)

        lista_cuadrante.append(cuadrante)

    # Guardar las nuevas columnas en la tabla de resultados
    tabla["cum_downtime_hr"] = lista_acum_horas
    tabla["cum_pct"] = lista_acum_pct
    tabla["mttr_hr"] = lista_mttr
    tabla["abc_class"] = lista_clase_abc
    tabla["quadrant"] = lista_cuadrante

    # Paso 5: regresion lineal para trazar rectas de iso-disponibilidad
    m, n, r2, prom_acum = regresion_lineal(lista_horas, lista_acum_pct)

    resumen = {
        "total_fallas": int(total_fallas),
        "total_horas": float(total_horas),
        "n_elementos": int(n_elementos),
        "lim_mttr": float(lim_mttr),
        "lim_fallas": float(lim_fallas),
        "pendiente_m": float(m),
        "intercepto_n": float(n),
        "r2": float(r2),
        "prom_acum_pct": float(prom_acum),
    }

    return tabla, resumen


def agrupar_eventos_mt65(tabla_eventos):
    """
    Toma los 46 eventos correctivos individuales del camion minero MT-65
    y los agrupa por componente (32 componentes unicos), sumando la cantidad
    de fallas y las horas totales de detencion de cada uno.
    """
    lista_comp = []
    lista_fallas = []
    lista_horas = []

    for i in range(len(tabla_eventos)):
        nombre = tabla_eventos["system_component_es"].iloc[i]
        horas = float(tabla_eventos["downtime_hr"].iloc[i])

        # Si el componente ya existe en nuestra lista, sumamos; si no, lo agregamos
        if nombre in lista_comp:
            pos = lista_comp.index(nombre)
            lista_fallas[pos] = lista_fallas[pos] + 1
            lista_horas[pos] = lista_horas[pos] + horas
        else:
            lista_comp.append(nombre)
            lista_fallas.append(1)
            lista_horas.append(horas)

    tabla_agrupada = pd.DataFrame({
        "system_component_es": lista_comp,
        "failures": lista_fallas,
        "downtime_hr": lista_horas,
    })
    return tabla_agrupada


def calcular_kpis_flota_d10t(total_fallas, total_ttr):
    """
    Calcula los KPIs anuales de confiabilidad y disponibilidad para la flota
    de 3 Bulldozers CAT D10T (26.280 horas calendario totales).
    """
    horas_calendario = n_equipos_d10t * horas_anio_equipo
    tbf_bruto = horas_calendario - total_ttr
    tbf_neto = horas_calendario - total_ttr - horas_pm_flota

    mttr = total_ttr / total_fallas
    mtbf_bruto = tbf_bruto / total_fallas
    mtbf_neto = tbf_neto / total_fallas

    disp_inherente = (mtbf_bruto / (mtbf_bruto + mttr)) * 100.0
    disp_neta = (mtbf_neto / (mtbf_neto + mttr)) * 100.0
    disp_operacional = (tbf_neto / horas_calendario) * 100.0
    indisponibilidad = 100.0 - disp_inherente

    kpis = {
        "horas_calendario": horas_calendario,
        "total_fallas": total_fallas,
        "ttr_hr": total_ttr,
        "pm_hr": horas_pm_flota,
        "tbf_bruto_hr": tbf_bruto,
        "tbf_neto_hr": tbf_neto,
        "mttr_hr": mttr,
        "mtbf_bruto_hr": mtbf_bruto,
        "mtbf_neto_hr": mtbf_neto,
        "disp_inherente_pct": disp_inherente,
        "disp_neta_pct": disp_neta,
        "disp_operacional_pct": disp_operacional,
        "indisponibilidad_pct": indisponibilidad,
    }
    return kpis


def evaluar_escenarios_d10t(tabla_sistemas, tabla_motor, kpis_base):
    """
    Evalua dos escenarios de mejora frente a la situacion base (2013):
      - Frente 1 (Control en cambio de turno): evitar paros imprevistos por
        filtro de aire saturado (id=1, 55 paros) y relleno de aceite (id=3, 25 paros).
      - Frente 2 (Stock critico en bodega): reducir el exceso de MTTR sobre
        el promedio del sistema en Enfriamiento (SEN) y los 3 modos Agudo-Cronicos
        del motor (id=2 Baja potencia, id=4 Escape/Multiple, id=5 Arranque).

    Se comparan: Base (0%), Conservador (50% de mejora) e Ideal / Cota Max (100%).
    """
    # --- 1) Exceso de horas en Sistema de Enfriamiento (SEN) respecto al MTTR medio de flota ---
    lim_mttr_flota = kpis_base["mttr_hr"]
    exceso_sen = 0.0
    for i in range(len(tabla_sistemas)):
        if tabla_sistemas["code"].iloc[i] == "SEN":
            horas_sen = float(tabla_sistemas["downtime_hr"].iloc[i])
            fallas_sen = float(tabla_sistemas["failures"].iloc[i])
            exceso = horas_sen - (fallas_sen * lim_mttr_flota)
            if exceso > 0.0:
                exceso_sen = exceso

    # --- 2) Exceso de horas en modos Agudo-Cronicos del motor (ids 2, 4 y 5) ---
    lim_mttr_motor = tabla_motor["downtime_hr"].sum() / tabla_motor["failures"].sum()
    exceso_motor = 0.0
    max_paros_prev = 0
    max_horas_prev = 0.0

    for i in range(len(tabla_motor)):
        id_modo = int(tabla_motor["id"].iloc[i])
        fallas_m = int(tabla_motor["failures"].iloc[i])
        horas_m = float(tabla_motor["downtime_hr"].iloc[i])

        # Modos evitables en cambio de turno: Filtro de aire (1) y Relleno aceite (3)
        if id_modo == 1 or id_modo == 3:
            max_paros_prev = max_paros_prev + fallas_m
            max_horas_prev = max_horas_prev + horas_m

        # Modos Agudo-Cronicos del motor: Baja potencia (2), Escape (4), Arranque (5)
        if id_modo == 2 or id_modo == 4 or id_modo == 5:
            exceso = horas_m - (fallas_m * lim_mttr_motor)
            if exceso > 0.0:
                exceso_motor = exceso_motor + exceso

    max_horas_stock = exceso_sen + exceso_motor

    # --- 3) Calcular los 3 escenarios (0%, 50%, 100%) ---
    nombres_esc = ["0. Base Case (2013)", "1. Conservative (50%)", "2. Ideal / Upper Bound"]
    fracciones = [0.0, 0.5, 1.0]

    lista_esc = []
    lista_paros_ev = []
    lista_ahorro_prev = []
    lista_ahorro_stock = []
    lista_ahorro_total = []
    lista_fallas_new = []
    lista_ttr_new = []
    lista_mttr_new = []
    lista_mtbf_new = []
    lista_disp_a = []
    lista_disp_aop = []

    for k in range(len(fracciones)):
        frac = fracciones[k]
        paros_evitados = int(round(max_paros_prev * frac))
        ahorro_prev = max_horas_prev * frac
        ahorro_stock = max_horas_stock * frac
        ahorro_total = ahorro_prev + ahorro_stock

        fallas_nuevas = kpis_base["total_fallas"] - paros_evitados
        ttr_nuevo = kpis_base["ttr_hr"] - ahorro_total
        tbf_bruto_nuevo = kpis_base["horas_calendario"] - ttr_nuevo
        tbf_neto_nuevo = tbf_bruto_nuevo - kpis_base["pm_hr"]

        mttr_nuevo = ttr_nuevo / fallas_nuevas
        mtbf_nuevo = tbf_bruto_nuevo / fallas_nuevas
        disp_a_nueva = (mtbf_nuevo / (mtbf_nuevo + mttr_nuevo)) * 100.0
        disp_aop_nueva = (tbf_neto_nuevo / kpis_base["horas_calendario"]) * 100.0

        lista_esc.append(nombres_esc[k])
        lista_paros_ev.append(paros_evitados)
        lista_ahorro_prev.append(round(ahorro_prev, 2))
        lista_ahorro_stock.append(round(ahorro_stock, 2))
        lista_ahorro_total.append(round(ahorro_total, 2))
        lista_fallas_new.append(fallas_nuevas)
        lista_ttr_new.append(round(ttr_nuevo, 2))
        lista_mttr_new.append(round(mttr_nuevo, 2))
        lista_mtbf_new.append(round(mtbf_nuevo, 2))
        lista_disp_a.append(round(disp_a_nueva, 2))
        lista_disp_aop.append(round(disp_aop_nueva, 2))

    tabla_escenarios = pd.DataFrame({
        "scenario": lista_esc,
        "stops_avoided": lista_paros_ev,
        "hrs_saved_prev": lista_ahorro_prev,
        "hrs_saved_stock": lista_ahorro_stock,
        "hrs_saved_total": lista_ahorro_total,
        "failures": lista_fallas_new,
        "ttr_hr": lista_ttr_new,
        "mttr_hr": lista_mttr_new,
        "mtbf_hr": lista_mtbf_new,
        "avail_inherent_pct": lista_disp_a,
        "avail_operational_pct": lista_disp_aop,
    })
    return tabla_escenarios


def calcular_repuestos_criticos(n_equipos=3):
    """
    Calcula el stock minimo mensual en bodega para los 12 grupos de repuestos
    criticos de la flota CAT D10T usando la regla:
        Stock Minimo = ceil(Consumo Anual Flota / 12) + 1 unidad de seguridad
    """
    # Datos base: (ranking, nombre del repuesto, criterio de criticidad, consumo anual flota)
    grupos = [
        (1,  "Hydraulic Hoses & Seal Kits (SHI)",                "Class A (#1 Hrs) | Chronic",        168),
        (2,  "C27 Engine Air Filters (SMO: 55 corr. + 70 PM)",   "Class A (#1 Fail.) | Chronic",      125),
        (3,  "24V Alternators, Harnesses & Sensors (SEL)",       "Class A Fleet | Chronic",           127),
        (4,  "AMOCS Radiator Modules & Seals (SEN)",             "Class A Fleet | Acute & Chronic",    67),
        (5,  "GET Cutting Edges, End Bits & Ripper Tips (GET)",  "Class B Freq. | Chronic",            65),
        (6,  "Powertrain & Torque Converter Seal Kits (STP)",    "Class B Hrs | Acute",                37),
        (7,  "Fuel Injectors / Injection Elements (SMO)",        "Class A Engine | Acute & Chronic",   32),
        (8,  "Track Rollers, Shoes & Bolts (SRO)",               "Class A Hrs | Acute",                26),
        (9,  "Exhaust Manifold & Gasket Kits (SMO)",             "Class A Engine | Acute & Chronic",   22),
        (10, "Chassis Wear Plates, Pins & Trunnions (SES)",      "Class B Hrs | Acute",                18),
        (11, "24V Electric Starter Motors (SMO)",                "Class A Engine | Acute & Chronic",   16),
        (12, "Major Structural / Turbo / Tank Spares (AOP/SMO)", "Class A Hrs | Acute",                11),
    ]

    lista_rank = []
    lista_nombre = []
    lista_criterio = []
    lista_anual = []
    lista_anual_eq = []
    lista_prom_mes = []
    lista_stock = []

    for fila in grupos:
        rank = fila[0]
        nombre = fila[1]
        criterio = fila[2]
        consumo_anual = fila[3]

        anual_por_eq = consumo_anual / n_equipos
        prom_mes = consumo_anual / 12.0
        stock_bodega = math.ceil(prom_mes) + 1

        lista_rank.append(rank)
        lista_nombre.append(nombre)
        lista_criterio.append(criterio)
        lista_anual.append(consumo_anual)
        lista_anual_eq.append(round(anual_por_eq, 2))
        lista_prom_mes.append(round(prom_mes, 2))
        lista_stock.append(stock_bodega)

    tabla_repuestos = pd.DataFrame({
        "rank": lista_rank,
        "spare_group": lista_nombre,
        "criticality": lista_criterio,
        "annual_fleet": lista_anual,
        "annual_per_unit": lista_anual_eq,
        "monthly_avg": lista_prom_mes,
        "min_warehouse_stock": lista_stock,
    })
    return tabla_repuestos


# ==============================================================================
# 3. EJECUCION DE CALCULOS Y TABLAS RESUMEN EN CONSOLA
# ==============================================================================

# --- Caso 1: Flota de 3 Bulldozers CAT D10T (Sistemas + Motor + Escenarios + Repuestos) ---
df_d10t_sys, res_d10t_sys = calcular_pareto_y_jackknife(df_d10t_sistemas_raw)
df_d10t_eng, res_d10t_eng = calcular_pareto_y_jackknife(df_d10t_motor_raw)
kpis_d10t = calcular_kpis_flota_d10t(res_d10t_sys["total_fallas"], res_d10t_sys["total_horas"])
df_escenarios = evaluar_escenarios_d10t(df_d10t_sys, df_d10t_eng, kpis_d10t)
df_repuestos = calcular_repuestos_criticos(n_equipos_d10t)

corte_80_d10t = calcular_corte_disponibilidad(res_d10t_sys["pendiente_m"], res_d10t_sys["intercepto_n"], 0.80)
corte_90_d10t = calcular_corte_disponibilidad(res_d10t_sys["pendiente_m"], res_d10t_sys["intercepto_n"], 0.90)
corte_80_eng  = calcular_corte_disponibilidad(res_d10t_eng["pendiente_m"], res_d10t_eng["intercepto_n"], 0.80)
corte_90_eng  = calcular_corte_disponibilidad(res_d10t_eng["pendiente_m"], res_d10t_eng["intercepto_n"], 0.90)

# --- Caso 2: Camion Minero MT-65 (agrupar 46 eventos en 32 componentes) ---
df_mt65_comp_raw = agrupar_eventos_mt65(df_mt65_eventos)
df_mt65_comp, res_mt65 = calcular_pareto_y_jackknife(df_mt65_comp_raw)
corte_75_mt65 = calcular_corte_disponibilidad(res_mt65["pendiente_m"], res_mt65["intercepto_n"], 0.75)
corte_prom_mt65 = calcular_corte_disponibilidad(res_mt65["pendiente_m"], res_mt65["intercepto_n"], res_mt65["prom_acum_pct"])

# --- Caso 3: Excavadora CAT 390 F (14 sistemas) ---
df_390f, res_390f = calcular_pareto_y_jackknife(df_390f_sistemas_raw)
corte_80_390f = calcular_corte_disponibilidad(res_390f["pendiente_m"], res_390f["intercepto_n"], 0.80)

# --- Imprimir resultados principales en consola ---
print("=" * 74)
print("1. FLOTA CAT D10T (3 BULLDOZERS — MINERA MANTOVERDE)")
print("=" * 74)
print(f"  Fallas totales / TTR correctivo  : {kpis_d10t['total_fallas']} fallas / {kpis_d10t['ttr_hr']:.2f} h")
print(f"  MTTR / MTBF Bruto / MTBF Neto    : {kpis_d10t['mttr_hr']:.2f} h / {kpis_d10t['mtbf_bruto_hr']:.2f} h / {kpis_d10t['mtbf_neto_hr']:.2f} h")
print(f"  Disp. Inherente A / Operac. A_op : {kpis_d10t['disp_inherente_pct']:.2f}% / {kpis_d10t['disp_operacional_pct']:.2f}%")
print(f"  Limites Jack-Knife Flota         : LIM_MTTR = {res_d10t_sys['lim_mttr']:.2f} h | LIM_FALLA = {res_d10t_sys['lim_fallas']:.2f}")
print(f"  Cortes Iso-Disponibilidad Flota  : 80% = {corte_80_d10t:.2f} h | 90% = {corte_90_d10t:.2f} h (R2 = {res_d10t_sys['r2']:.4f})")
print(f"  Cortes Iso-Disponibilidad Motor  : 80% = {corte_80_eng:.2f} h | 90% = {corte_90_eng:.2f} h (R2 = {res_d10t_eng['r2']:.4f})")

print("\nEscenarios de Mejora (Flota CAT D10T):")
cols_mostrar = ["scenario", "stops_avoided", "hrs_saved_total", "mttr_hr", "mtbf_hr", "avail_inherent_pct", "avail_operational_pct"]
print(df_escenarios[cols_mostrar].to_string(index=False))

print("\nStock Minimo Mensual de Repuestos Criticos (12 Grupos):")
print(df_repuestos[["rank", "spare_group", "annual_fleet", "monthly_avg", "min_warehouse_stock"]].to_string(index=False))

print("\n" + "=" * 74)
print("2. BENCHMARK: CAMION MT-65 (32 COMPONENTES) Y EXCAVADORA CAT 390 F (14 SISTEMAS)")
print("=" * 74)
print(f"  MT-65    : {res_mt65['total_fallas']} fallas | {res_mt65['total_horas']:.2f} h | "
      f"LIM_MTTR = {res_mt65['lim_mttr']:.2f} h | LIM_FALLA = {res_mt65['lim_fallas']:.2f} | "
      f"Corte 75% = {corte_75_mt65:.2f} h | Prom ({res_mt65['prom_acum_pct']*100:.0f}%) = {corte_prom_mt65:.2f} h")
print(f"  CAT 390F : {res_390f['total_fallas']} fallas | {res_390f['total_horas']:.2f} h | "
      f"LIM_MTTR = {res_390f['lim_mttr']:.2f} h | LIM_FALLA = {res_390f['lim_fallas']:.2f} | "
      f"Corte 80% = {corte_80_390f:.2f} h")


# ==============================================================================
# 4. GRAFICOS DE PARETO, JACK-KNIFE Y ESCENARIOS (3 FIGURAS)
# ==============================================================================

# Paletas de colores fijas para cuadrantes de Jack-Knife y clases Pareto ABC
COLORES_CUADRANTE = {
    "Acute & Chronic": "#C0392B",   # Rojo (prioridad critica)
    "Acute":           "#D35400",   # Naranjo (reparacion larga)
    "Chronic":         "#2980B9",   # Azul (muy repetitiva)
    "Inert":           "#7F8C8D",   # Gris (bajo impacto)
}

COLORES_ABC = {
    "A": "#1F4E79",   # Azul oscuro (Clase A <= 80%)
    "B": "#5B9BD5",   # Azul medio  (Clase B 80-95%)
    "C": "#B4C7E7",   # Celeste     (Clase C > 95%)
}


def dibujar_jackknife(ax, tabla, resumen, col_etiqueta, titulo, rectas_iso,
                      xlim, ylim, desplazamientos, ticks_x=None, pos_inerte=(0.03, 0.04)):
    """
    Dibuja un diagrama de Jack-Knife en escala log-log (Fallas vs MTTR)
    en el eje 'ax' entregado, incluyendo limites medios, diagonales de
    iso-disponibilidad, colores por cuadrante y etiquetas de cada punto.
    """
    lim_ff = resumen["lim_fallas"]
    lim_mttr = resumen["lim_mttr"]

    # 1. Sombreado suave en las zonas de mayor criticidad
    ax.axvspan(lim_ff, xlim[1], ymin=0, ymax=1, color="#FDF2E9", alpha=0.20, zorder=0)
    ax.axhspan(lim_mttr, ylim[1], xmin=0, xmax=1, color="#FDEDEC", alpha=0.20, zorder=0)

    # 2. Lineas rectas de los limites medios (cruces de cuadrantes)
    ax.axhline(lim_mttr, color="#B03A2E", linewidth=1.4, linestyle="-", zorder=2,
               label=f"Mean MTTR ({lim_mttr:.2f} h)")
    ax.axvline(lim_ff, color="#5B2C6F", linewidth=1.4, linestyle="-", zorder=2,
               label=f"Mean Failures ({lim_ff:.2f})")

    # 3. Diagonales de iso-disponibilidad: MTTR = C / Fallas
    x_linea = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 200)
    for recta in rectas_iso:
        nombre_recta = recta[0]
        valor_c = recta[1]
        color_recta = recta[2]
        estilo_recta = recta[3]
        if valor_c > 0:
            y_linea = valor_c / x_linea
            ax.plot(x_linea, y_linea, color=color_recta, linewidth=1.5,
                    linestyle=estilo_recta, zorder=2,
                    label=f"{nombre_recta} ({valor_c:.1f} h)")

    # 4. Puntos de cada subsistema/componente agrupados por cuadrante
    orden_cuadrantes = ["Acute & Chronic", "Acute", "Chronic", "Inert"]
    for cuad in orden_cuadrantes:
        x_pts = []
        y_pts = []
        for i in range(len(tabla)):
            if tabla["quadrant"].iloc[i] == cuad:
                x_pts.append(tabla["failures"].iloc[i])
                y_pts.append(tabla["mttr_hr"].iloc[i])

        if len(x_pts) > 0:
            ax.scatter(x_pts, y_pts, s=58, color=COLORES_CUADRANTE[cuad],
                       edgecolors="white", linewidth=0.8, zorder=4, label=cuad)

    # 5. Etiquetas de texto junto a cada punto
    for i in range(len(tabla)):
        etiqueta = str(tabla[col_etiqueta].iloc[i])
        if etiqueta == "":
            continue

        if etiqueta in desplazamientos:
            dx, dy = desplazamientos[etiqueta]
        else:
            dx, dy = (5, 4)

        if tabla["quadrant"].iloc[i] == "Acute & Chronic":
            peso_fuente = "bold"
        else:
            peso_fuente = "normal"

        ax.annotate(
            etiqueta,
            xy=(tabla["failures"].iloc[i], tabla["mttr_hr"].iloc[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight=peso_fuente,
            color="#1C2833",
            zorder=5,
        )

    # 6. Escala logaritmica base 10 y formato numerico limpio en los ejes
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    if ticks_x is not None:
        ax.set_xticks(ticks_x)
        ax.set_xticklabels([str(t) for t in ticks_x])
        ax.xaxis.set_minor_locator(plt.NullLocator())
    else:
        ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%g"))
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%g"))

    ax.grid(True, which="major", linestyle=":", alpha=0.55)
    ax.grid(True, which="minor", linestyle=":", alpha=0.20)
    ax.set_xlabel("Number of Failures [#] (Log Scale)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Mean Time to Repair — MTTR [h] (Log Scale)", fontsize=9.5, fontweight="bold")
    ax.set_title(titulo, fontsize=10.5, fontweight="bold", pad=10)

    # 7. Recuadros con los nombres de los 4 cuadrantes
    caja_estilo = {"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#BDC3C7", "linewidth": 0.7}
    ax.text(0.03, 0.96, "ACUTE\n(Low Freq, High MTTR)", transform=ax.transAxes,
            va="top", ha="left", color="#D35400", fontsize=7.4, fontweight="bold", alpha=0.88, bbox=caja_estilo)
    ax.text(0.97, 0.96, "ACUTE & CHRONIC\n(Critical Priority)", transform=ax.transAxes,
            va="top", ha="right", color="#C0392B", fontsize=7.4, fontweight="bold", alpha=0.88, bbox=caja_estilo)
    ax.text(pos_inerte[0], pos_inerte[1], "INERT\n(Low Impact)", transform=ax.transAxes,
            va="bottom", ha="left", color="#5D6D7E", fontsize=7.4, fontweight="bold", alpha=0.88, bbox=caja_estilo)
    ax.text(0.97, 0.04, "CHRONIC\n(High Freq, Low MTTR)", transform=ax.transAxes,
            va="bottom", ha="right", color="#2980B9", fontsize=7.4, fontweight="bold", alpha=0.88, bbox=caja_estilo)

    # Leyenda ordenada debajo del grafico
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=7.6,
              framealpha=0.95, ncol=3, columnspacing=1.0, handletextpad=0.5)


# ------------------------------------------------------------------------------
# FIGURA 1: Flota 3x CAT D10T — Pareto ABC (izquierda) + Jack-Knife (derecha)
# ------------------------------------------------------------------------------
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

# Panel A: Diagrama de Pareto ABC por horas de parada
pos_x = np.arange(len(df_d10t_sys))
colores_barras = []
for i in range(len(df_d10t_sys)):
    clase_i = df_d10t_sys["abc_class"].iloc[i]
    colores_barras.append(COLORES_ABC[clase_i])

barras = ax1.bar(pos_x, df_d10t_sys["downtime_hr"], color=colores_barras,
                 edgecolor="#1B2631", linewidth=0.5, zorder=3)
ax1.set_xticks(pos_x)
ax1.set_xticklabels(df_d10t_sys["code"], fontsize=8.8, fontweight="bold")
ax1.set_ylabel("Corrective Downtime [hours/year]", fontsize=9.5, fontweight="bold", color="#1F4E79")
ax1.set_xlabel("CAT D10T Functional Subsystems", fontsize=9.5, fontweight="bold")
ax1.set_ylim(0, 1380)
ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

# Mostrar valor sobre las barras mas altas (>= 200 h)
for i in range(len(barras)):
    valor_h = float(df_d10t_sys["downtime_hr"].iloc[i])
    if valor_h >= 200:
        x_centro = barras[i].get_x() + barras[i].get_width() / 2.0
        ax1.text(x_centro, valor_h + 22, f"{valor_h:.0f}", ha="center", va="bottom",
                 fontsize=7.6, color="#1C2833")

# Segundo eje Y para la curva de porcentaje acumulado
ax1_der = ax1.twinx()
ax1_der.plot(pos_x, df_d10t_sys["cum_pct"] * 100.0, color="#C0392B", marker="o",
             markersize=4.8, linewidth=2.0, zorder=4, label="Cumulative %")
ax1_der.axhline(80.0, color="#27AE60", linestyle="--", linewidth=1.2, alpha=0.85, label="Class A Cutoff (80%)")
ax1_der.axhline(95.0, color="#F39C12", linestyle=":", linewidth=1.2, alpha=0.85, label="Class B Cutoff (95%)")
ax1_der.set_ylabel("Cumulative Downtime [%]", fontsize=9.5, fontweight="bold", color="#C0392B")
ax1_der.set_ylim(0, 112)

leyenda_abc = [
    Patch(facecolor=COLORES_ABC["A"], edgecolor="#1B2631", label="Class A (<=80%: 6 systems, 78.3%)"),
    Patch(facecolor=COLORES_ABC["B"], edgecolor="#1B2631", label="Class B (80-95%: 3 systems)"),
    Patch(facecolor=COLORES_ABC["C"], edgecolor="#1B2631", label="Class C (>95%: 4 systems)"),
]
handles_der, labels_der = ax1_der.get_legend_handles_labels()
ax1.legend(handles=leyenda_abc + handles_der, loc="upper center", bbox_to_anchor=(0.5, -0.15),
           fontsize=7.6, framealpha=0.95, ncol=2)
ax1.set_title("A) Pareto ABC Analysis by Downtime\n(3x CAT D10T — 5,689.2 h / 756 Failures)",
              fontsize=10.5, fontweight="bold", pad=10)

# Panel B: Jack-Knife Log-Log de los 13 subsistemas
desp_d10t = {
    "SEN": (7, 4),   "SHI": (-12, 8), "SMO": (7, -6),  "SEL": (-10, -13),
    "GET": (7, -8),  "AOP": (7, 3),   "SES": (7, 3),   "SRO": (7, 3),
    "STP": (7, 3),   "SCA": (-24, -10), "SAC": (7, -4), "SLU": (7, 3), "SFR": (7, 3),
}
dibujar_jackknife(
    ax2, df_d10t_sys, res_d10t_sys,
    col_etiqueta="code",
    titulo="B) Log-Log Jack-Knife Diagram (13 Subsystems)\nWith 80% & 90% Iso-Availability Lines",
    rectas_iso=[
        ("80% Iso-Line", corte_80_d10t, "#27AE60", "--"),
        ("90% Iso-Line", corte_90_d10t, "#C0392B", "--"),
    ],
    xlim=(0.75, 450), ylim=(0.3, 130),
    desplazamientos=desp_d10t,
    pos_inerte=(0.03, 0.04),
)

fig1.suptitle("Flagship Study: Heavy Mining Fleet Reliability — 3x Caterpillar D10T Bulldozers (Minera Mantoverde)",
              fontsize=12.2, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.04, 1, 0.94])
plt.savefig("fig1_d10t_pareto_jackknife.png", dpi=220, bbox_inches="tight")
plt.close(fig1)


# ------------------------------------------------------------------------------
# FIGURA 2: Motor C27 ACERT (20 modos) + Escenarios de Disponibilidad
# ------------------------------------------------------------------------------
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.8), gridspec_kw={"width_ratios": [1.22, 0.95]})

# Etiquetas cortas para los 20 modos del motor (para evitar superposicion visual)
etiquetas_motor = {
    1: "1: Air Filter (55)",   2: "2: Low Power (32)",    3: "3: Oil Top-Up (25)",
    4: "4: Exhaust/Manif. (22)", 5: "5: Starter (16)",    6: "6: Fuel Leak (7)",
    7: "7: High Temp (4)",     8: "8: Shutdown",          9: "9: ECM Code",
    10: "10: Fuel Tank",       11: "11: Water Sep.",      12: "12: Smoke",
    13: "13",                  14: "14",                  15: "15",
    16: "16: Alt.",            17: "17: Dust",            18: "18: Turbo",
    19: "19",                  20: "20",
}

df_eng_plot = df_d10t_eng.copy()
lista_etq_eng = []
lista_mttr_vis = []
for i in range(len(df_eng_plot)):
    id_m = int(df_eng_plot["id"].iloc[i])
    lista_etq_eng.append(etiquetas_motor[id_m])

    # Ajuste visual minimo solo para el modo 11 (0.01 h) para que sea visible en el grafico log
    mttr_val = float(df_eng_plot["mttr_hr"].iloc[i])
    if mttr_val < 0.14:
        mttr_val = 0.14
    lista_mttr_vis.append(mttr_val)

df_eng_plot["short_lbl"] = lista_etq_eng
df_eng_plot["mttr_hr"] = lista_mttr_vis

desp_motor = {
    "2: Low Power (32)": (6, 8),      "4: Exhaust/Manif. (22)": (-10, -15),
    "5: Starter (16)": (-32, 11),     "3: Oil Top-Up (25)": (-42, -15),
    "1: Air Filter (55)": (-52, -15), "6: Fuel Leak (7)": (-44, 8),
    "7: High Temp (4)": (6, 4),       "8: Shutdown": (6, -3),
    "9: ECM Code": (6, 4),            "10: Fuel Tank": (6, -3),
    "18: Turbo": (6, 2),              "17: Dust": (6, 4),
    "12: Smoke": (6, -5),             "16: Alt.": (6, -5),
    "13": (6, 1),  "15": (6, 2),      "14": (16, -2),
    "20": (6, -2), "19": (6, -8),     "11: Water Sep.": (6, -3),
}

dibujar_jackknife(
    ax1, df_eng_plot, res_d10t_eng,
    col_etiqueta="short_lbl",
    titulo="A) CAT C27 ACERT Engine — 20 Failure Modes Jack-Knife\n(178 Failures | 948.9 h Downtime)",
    rectas_iso=[
        ("80% Iso-Line", corte_80_eng, "#27AE60", "--"),
        ("90% Iso-Line", corte_90_eng, "#C0392B", "--"),
    ],
    xlim=(0.78, 130), ylim=(0.07, 135),
    desplazamientos=desp_motor,
    pos_inerte=(0.24, 0.04),
)

# Panel B: Grafico de barras comparativo de los 3 escenarios de disponibilidad
x_esc = np.arange(len(df_escenarios))
ancho = 0.34
barras_A = ax2.bar(x_esc - ancho / 2, df_escenarios["avail_inherent_pct"], ancho,
                   color="#1F4E79", edgecolor="#1B2631", label="Inherent Availability (A)")
barras_Aop = ax2.bar(x_esc + ancho / 2, df_escenarios["avail_operational_pct"], ancho,
                     color="#2E86C1", edgecolor="#1B2631", label="Operational Availability (A_op)")

ax2.axhline(80.0, color="#27AE60", linestyle="--", linewidth=1.4, label="80% Target Availability")
ax2.set_ylim(70, 84.5)
ax2.set_xticks(x_esc)
ax2.set_xticklabels(["Base Case\n(2013 Actual)", "Conservative\n(50% Impact)", "Ideal Bound\n(100% Impact)"],
                    fontsize=9.0, fontweight="bold")
ax2.set_ylabel("Fleet Availability [%]", fontsize=9.5, fontweight="bold")
ax2.set_title("B) Simulated Fleet Availability Scenarios\n(Shift Controls + Critical Spares Stocking)",
              fontsize=10.5, fontweight="bold", pad=10)
ax2.grid(axis="y", linestyle=":", alpha=0.5)

# Porcentajes sobre cada barra
for barra in list(barras_A) + list(barras_Aop):
    altura = barra.get_height()
    ax2.text(barra.get_x() + barra.get_width() / 2.0, altura + 0.25, f"{altura:.2f}%",
             ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1C2833")

# Etiquetas inferiores de ahorro de horas y paros evitados
for i in range(len(df_escenarios)):
    ahorro_i = float(df_escenarios["hrs_saved_total"].iloc[i])
    paros_i = int(df_escenarios["stops_avoided"].iloc[i])
    mtbf_i = float(df_escenarios["mtbf_hr"].iloc[i])

    if ahorro_i > 0:
        ax2.text(i, 71.0, f"-{ahorro_i:.1f} h/yr\n(-{paros_i} stops)",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E8449",
                 bbox={"boxstyle": "round,pad=0.25", "facecolor": "#EAFAF1", "edgecolor": "#27AE60", "linewidth": 0.8})
    else:
        ax2.text(i, 71.0, f"5,689.2 h TTR\nMTBF: {mtbf_i:.1f} h",
                 ha="center", va="bottom", fontsize=8.0, color="#566573",
                 bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F4F6F7", "edgecolor": "#BDC3C7", "linewidth": 0.8})

ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8.0, framealpha=0.95, ncol=2)
fig2.suptitle("CAT D10T Deep Dive: C27 ACERT Engine Failure Modes & Quantified Maintenance Impact",
              fontsize=12.2, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.04, 1, 0.94])
plt.savefig("fig2_d10t_engine_and_scenarios.png", dpi=220, bbox_inches="tight")
plt.close(fig2)


# ------------------------------------------------------------------------------
# FIGURA 3: Benchmark entre equipos — MT-65 (componentes) vs CAT 390 F (sistemas)
# ------------------------------------------------------------------------------
fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.8))

# Panel A: Camion MT-65 (etiquetar solo los componentes mas relevantes)
etiquetas_mt65 = {
    "Hidráulico - Cilindro de dirección":     "Hyd: Steering Cyl. (116h)",
    "Hidráulico - Suspensión":                "Hyd: Suspension (112h)",
    "Estructura - Protección de transmisión": "Struct: Trans. Guard (45h)",
    "Motor - Refrigerante":                   "Eng: Coolant (3x, 20h)",
    "Eléctrico - Corte eléctrico":            "Elec: Power Cut (2x, 18h)",
    "Neumáticos - Llanta doblada":            "Tires: Bent Rim (16.5h)",
    "Neumáticos - Neumático pinchado":        "Tires: Puncture (3x)",
    "Hidráulico - Ducto de suspensión":       "Hyd: Susp. Hose (15h)",
    "Cabina - A/C":                           "Cab: A/C (3x)",
    "Motor - Radiador":                       "Eng: Radiator (4x)",
    "Cabina - Asiento":                       "Cab: Seat (2x)",
    "Motor - Fuga de aceite motor":           "Eng: Oil Leak (2x)",
    "Transmisión - PTO":                      "Trans: PTO (2x)",
}

df_mt65_plot = df_mt65_comp.copy()
lista_etq_mt65 = []
for i in range(len(df_mt65_plot)):
    comp_es = df_mt65_plot["system_component_es"].iloc[i]
    if comp_es in etiquetas_mt65:
        lista_etq_mt65.append(etiquetas_mt65[comp_es])
    else:
        lista_etq_mt65.append("")
df_mt65_plot["lbl"] = lista_etq_mt65

desp_mt65 = {
    "Hyd: Steering Cyl. (116h)": (7, 5),   "Hyd: Suspension (112h)": (7, -9),
    "Struct: Trans. Guard (45h)": (7, 4),  "Eng: Coolant (3x, 20h)": (7, 4),
    "Elec: Power Cut (2x, 18h)": (7, -3),  "Tires: Bent Rim (16.5h)": (7, 6),
    "Hyd: Susp. Hose (15h)": (7, -6),      "Tires: Puncture (3x)": (7, 2),
    "Cab: A/C (3x)": (7, -10),             "Eng: Radiator (4x)": (-28, 9),
    "Cab: Seat (2x)": (7, -3),             "Eng: Oil Leak (2x)": (7, -3),
    "Trans: PTO (2x)": (7, -3),
}

dibujar_jackknife(
    ax1, df_mt65_plot, res_mt65,
    col_etiqueta="lbl",
    titulo="A) MT-65 Mining Truck — 32 Components Jack-Knife\n(46 Failures | 493.4 h Downtime)",
    rectas_iso=[
        ("75% Iso-Line", corte_75_mt65, "#27AE60", "--"),
        (f"Mean ({res_mt65['prom_acum_pct']*100:.0f}%)", corte_prom_mt65, "#C0392B", "--"),
    ],
    xlim=(0.85, 7.5), ylim=(0.18, 360),
    desplazamientos=desp_mt65,
    ticks_x=[1, 2, 3, 4, 5, 6, 7],
    pos_inerte=(0.24, 0.04),
)

# Panel B: Excavadora CAT 390 F (14 sistemas)
desp_390f = {
    "Traction": (7, 3),     "Hydraulic": (7, 4),     "Greasing": (-16, -13),
    "Cooling": (7, -2),     "Electrical": (7, 4),    "Starting": (7, 4),
    "Control": (-14, 7),    "Lubrication": (7, 4),   "Structural": (7, 3),
    "Engine": (7, 3),       "Implements": (-58, 7),  "Lighting": (7, 4),
    "Others": (7, 4),       "ECM": (7, -7),
}

dibujar_jackknife(
    ax2, df_390f, res_390f,
    col_etiqueta="system_en",
    titulo="B) CAT 390 F Excavator — 14 Systems Jack-Knife\n(181 Failures | 1,283.5 h Downtime)",
    rectas_iso=[
        ("80% Iso-Line", corte_80_390f, "#27AE60", "--"),
    ],
    xlim=(1.0, 95), ylim=(0.75, 115),
    desplazamientos=desp_390f,
    pos_inerte=(0.03, 0.04),
)

fig3.suptitle("Cross-Equipment Reliability Benchmark: Haul Truck (Component Level) vs. Hydraulic Excavator (System Level)",
              fontsize=12.0, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.04, 1, 0.94])
plt.savefig("fig3_mt65_and_cat390f_comparison.png", dpi=220, bbox_inches="tight")
plt.close(fig3)

print("\nFiguras generadas correctamente:")
print("  - fig1_d10t_pareto_jackknife.png")
print("  - fig2_d10t_engine_and_scenarios.png")
print("  - fig3_mt65_and_cat390f_comparison.png")
