"""simulator.py

Simulador Monte Carlo de políticas de inventario.

Principales responsabilidades:
- simular el comportamiento diario de un SKU/subcategoría bajo una política (Q, ROP)
- agregar métricas (fill rate, lost sales, inventario medio)
- proporcionar una función `compare_policies` que evalúa varias subcategorías y devuelve
  un resumen para visualizar en el dashboard.
"""

import os
import math
import random
import numpy as np
import pandas as pd
from tqdm import trange

from models_inventory import eoq, epq, safety_stock, rop, suggest_s_S

DEFAULT_LT_MEAN = 7.0
DEFAULT_LT_STD = 2.0

POLICY_DESCRIPTIONS = {
    'EOQ': 'Política basada en EOQ: se calcula un lote de pedido óptimo y se revisa el inventario con un punto de reorden básico.',
    'EOQ_ROP': 'Política EOQ + ROP: combina EOQ para el tamaño de pedido y ROP con safety stock para proteger contra variabilidad.',
    'EPQ': 'Política basada en EPQ: optimiza el tamaño de producción/lote, útil para procesos de fabricación o recepción en tandas.'
}


def policy_descriptions(policy_key: str) -> str:
    return POLICY_DESCRIPTIONS.get(policy_key, 'Política no definida.')


def simulate_one_item(demand_annual, Q, ROP, lead_time_mean=DEFAULT_LT_MEAN, lead_time_std=DEFAULT_LT_STD,
                      demand_dist='poisson', days=365, seed=None):
    """Simulación discreta por día de inventario para una política (Q, ROP).

    Retorna diccionario con métricas básicas.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    demand_lambda = demand_annual / 365.0
    inv = int(max(Q, ROP + Q))  # inventario inicial: suficiente para evitar arranque vacío

    on_order = []
    total_demand = 0
    lost_sales = 0
    holding_sum = 0
    orders_placed = 0

    for day in range(int(days)):
        arrivals = [o for o in on_order if o[0] == day]
        for a in arrivals:
            inv += a[1]
        on_order = [o for o in on_order if o[0] > day]

        if demand_dist == 'poisson':
            d = np.random.poisson(demand_lambda)
        else:
            d = max(0, int(np.random.normal(demand_lambda, math.sqrt(demand_lambda))))

        total_demand += d

        if d <= inv:
            inv -= d
        else:
            lost_sales += (d - inv)
            inv = 0

        pending_qty = sum([q for (_, q) in on_order])
        if inv <= ROP and pending_qty == 0:
            lt = max(1, int(round(np.random.normal(lead_time_mean, lead_time_std))))
            arrival = day + lt
            on_order.append((arrival, int(Q)))
            orders_placed += 1

        holding_sum += inv

    avg_inventory = holding_sum / days
    fill_rate = 1.0 - (lost_sales / total_demand) if total_demand > 0 else 1.0

    return {
        'demand_total': total_demand,
        'lost_sales': lost_sales,
        'fill_rate': fill_rate,
        'avg_inventory': avg_inventory,
        'orders_placed': orders_placed
    }


def choose_policy_parameters(row, policy, service_level, use_abc_service=False,
                              lead_time_mean=DEFAULT_LT_MEAN, lead_time_std=DEFAULT_LT_STD):
    # Si se elige usar niveles ABC, sobreescribimos el service_level con el valor por fila
    if use_abc_service and 'service_level' in row and not np.isnan(row['service_level']):
        service_level = float(row['service_level'])

    # Estimaciones de demanda diaria y su desviación (usadas para safety stock)
    demand = float(row['demanda_anual_total'])
    demand_mean_day = demand / 365.0
    demand_std_day = math.sqrt(demand_mean_day)

    # Elegir Q: preferimos EPQ si está disponible y se pidió EPQ
    if policy == 'EPQ' and 'EPQ' in row and not np.isnan(row['EPQ']):
        Q = int(round(float(row['EPQ'])))
    else:
        Q = int(round(float(row.get('EOQ', max(1, demand / 10)))))

    # Calcular ROP según la política: si EOQ+ROP usamos safety stock; EOQ solo usa demanda durante LT
    if policy == 'EOQ_ROP':
        if 'ROP' in row and not np.isnan(row['ROP']):
            ROP = int(round(row['ROP']))
        else:
            ss = safety_stock(service_level, demand_mean_day, demand_std_day,
                              lead_time_mean_days=lead_time_mean, lead_time_std_days=lead_time_std)
            ROP = int(round(rop(demand_mean_day, lead_time_mean, ss)))
    elif policy == 'EOQ':
        ROP = int(round(demand_mean_day * lead_time_mean))
    else:
        # Política por defecto: intentar usar ROP de la fila, si no calcular SS
        if 'ROP' in row and not np.isnan(row['ROP']):
            ROP = int(round(row['ROP']))
        else:
            ss = safety_stock(service_level, demand_mean_day, demand_std_day,
                              lead_time_mean_days=lead_time_mean, lead_time_std_days=lead_time_std)
            ROP = int(round(rop(demand_mean_day, lead_time_mean, ss)))

    return Q, ROP


def compare_policies(df_inventory, policy='EOQ_ROP', service_level=0.95,
                     use_abc_service=False, n_sim=100, days=365, sample_n=5):
    """Ejecuta simulaciones sobre `sample_n` items del dataframe `df_inventory`.

    Se espera que `df_inventory` contenga columnas: 'demanda_anual_total', 'EOQ', 'H'.
    """
    results = []

    # Tomar una muestra determinística del dataframe para reproducibilidad
    df = df_inventory.sample(n=min(sample_n, len(df_inventory)), random_state=42).reset_index(drop=True)

    for idx, row in df.iterrows():
        demand = float(row['demanda_anual_total'])
        Q, ROP = choose_policy_parameters(row, policy, service_level, use_abc_service=use_abc_service)

        # Ejecutar n_sim repeticiones y acumular métricas
        metrics_acc = {'fill_rate': [], 'avg_inventory': [], 'lost_sales': [], 'orders_placed': []}
        for s in range(n_sim):
            sim = simulate_one_item(demand, Q, ROP, days=days, seed=s)
            for k in metrics_acc.keys():
                metrics_acc[k].append(sim[k])

        # Agregar resultados estadísticos por subcategoría
        result = {
            'category': row.get('category', 'cat'),
            'sub_category': row.get('sub_category', 'sub'),
            'policy': policy,
            'Q': Q,
            'ROP': ROP,
            'fill_rate_mean': np.mean(metrics_acc['fill_rate']),
            'fill_rate_std': np.std(metrics_acc['fill_rate']),
            'avg_inventory_mean': np.mean(metrics_acc['avg_inventory']),
            'lost_sales_mean': np.mean(metrics_acc['lost_sales']),
            'orders_placed_mean': np.mean(metrics_acc['orders_placed'])
        }
        results.append(result)

    return pd.DataFrame(results)

if __name__ == '__main__':
    ruta = os.path.join('data', 'inventario_por_subcategoria.csv')
    if not os.path.exists(ruta):
        print('No se encontró inventario_por_subcategoria.csv. Ejecuta pipeline_preprocs.py primero.')
    else:
        df_inv = pd.read_csv(ruta)
        res = compare_policies(df_inv, n_sim=50, sample_n=3)
        print(res)