"""models_inventory.py

Funciones numéricas y utilidades para modelos de inventario usados por el
pipeline y el simulador.

Contiene implementaciones directas de EOQ/EPQ, safety stock y ROP, además de
helpers para clasificación ABC y mapeo de niveles de servicio.
"""

import math
import numpy as np
from scipy.stats import norm

def eoq(demand_annual, S, H):
    """Economic Order Quantity (EOQ).

    demand_annual: demanda anual (unidades)
    S: costo por pedido
    H: costo de mantenimiento por unidad por año
    """
    # Protecciones básicas frente a entradas inválidas
    if demand_annual <= 0 or H <= 0:
        return 0

    # Fórmula clásica EOQ = sqrt(2DS/H)
    # - D: demanda anual
    # - S: costo por pedido (setup)
    # - H: costo de mantenimiento por unidad/año
    return math.sqrt((2 * demand_annual * S) / H)

def epq(demand_annual, S, H, p, d):
    """Economic Production Quantity (EPQ).

    p: tasa de producción (unidades/año)
    d: demanda (unidades/año)
    """
    # EPQ incorpora la tasa de producción p > d. Si p <= d, el modelo no es válido
    if p <= d:
        raise ValueError("La tasa de producción debe ser mayor que la demanda (p > d).")

    # Fórmula: EOQ adaptada cuando la recepción es gradual (producción propia)
    return math.sqrt((2 * demand_annual * S) / (H * (1 - d / p)))

def z_from_service_level(service_level):
    # Transformar nivel de servicio (ej. 0.95) en valor z de la distribución normal
    return norm.ppf(service_level)

def safety_stock(service_level, demand_mean_per_day, demand_std_per_day, lead_time_mean_days, lead_time_std_days):
    """Estimación de safety stock usando aproximación de varianza separable.

    Varianza de la demanda durante el lead time ≈ LT_mean * sigma_d^2 + (d_mean^2) * sigma_LT^2
    """
    # z: cuantil normal asociado al service level
    z = z_from_service_level(service_level)

    # Varianzas de demanda diaria y lead time (asumimos independencia aproximada)
    var_d = demand_std_per_day ** 2
    var_lt = lead_time_std_days ** 2

    # Varianza aproximada de la demanda durante lead time:
    # Var(D*LT) ≈ LT_mean * var_d + (d_mean^2) * var_lt
    sigma_lt_demand = math.sqrt(max(0.0, lead_time_mean_days * var_d + (demand_mean_per_day ** 2) * var_lt))

    # Safety stock = z * sigma(demanda durante LT)
    return z * sigma_lt_demand

def rop(demand_mean_per_day, lead_time_mean_days, safety_stock_qty):
    # Reorder point = demanda esperada durante lead time + safety stock
    return demand_mean_per_day * lead_time_mean_days + safety_stock_qty

def total_cost_annual(demand_annual, Q, S, H, unit_cost=0.0):
    """Costo anual aproximado: costo de pedidos + costo de mantenimiento.

    unit_cost se deja para extender (pero no usado en holding calculado aquí).
    """
    if Q <= 0:
        return float('inf')

    # Costo anual = costo de pedidos (D/Q * S) + costo de mantenimiento (Q/2 * H)
    ordering = (demand_annual / Q) * S
    holding = (Q / 2) * H
    return ordering + holding

def abc_classification(df, value_col='valor_total'):
    """Clasifica los registros en A/B/C según su contribución acumulada de valor."""
    df = df.copy()
    df = df.sort_values(value_col, ascending=False).reset_index(drop=True)
    total_value = float(df[value_col].sum())
    if total_value <= 0:
        df['abc_class'] = 'C'
        return df

    df['valor_acum_pct'] = df[value_col].cumsum() / total_value

    # Regla simple: A = top 20% del valor acumulado, B = siguiente 30%, C = resto
    def classify(pct):
        if pct <= 0.20:
            return 'A'
        if pct <= 0.50:
            return 'B'
        return 'C'

    df['abc_class'] = df['valor_acum_pct'].apply(classify)
    return df


def service_level_for_class(abc_class: str) -> float:
    """Devuelve el nivel de servicio asociado a cada clase ABC."""
    return {
        'A': 0.98,
        'B': 0.95,
        'C': 0.90
    }.get(str(abc_class).upper(), 0.90)


def suggest_s_S(Q, rop, demand_mean_per_day):
    """Heurística simple: s = ROP/2, S = ROP + Q (o Q si se quiere basada en EOQ)."""
    s = max(0, int(rop // 2))
    S = max(int(rop + Q), int(Q))
    return s, S

if __name__ == '__main__':
    # Prueba rápida
    print('EOQ ejemplo:', eoq(12000, S=50, H=2))
    print('Safety stock ejemplo:', safety_stock(0.95, 30, 5, 7, 2))