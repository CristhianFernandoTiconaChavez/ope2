"""opt_network.py

Simple MILP for selecting Centers of Distribution (CD) and assigning regional demand.

This module provides a small, self-contained example that reproduces the "Optimización
de la red de distribución" described in the project PDF. It creates a facility-location
model using `pulp` and a few sensible defaults. The model can be run with the
project's `inventario_por_subcategoria.csv` to obtain a first feasible network.

Usage example:
    python -m opt_network

Outputs a CSV at `data/opt_network_solution.csv` with chosen centers and allocations.
"""
import os
from typing import Dict, List
import pandas as pd
import pulp


def build_region_demands(inventario_df: pd.DataFrame, regions: List[str] = None) -> Dict[str, float]:
    """Create a simple regional demand vector from total demand.

    If the dataset does not contain regions, this function splits total demand across
    a small set of synthetic regions using fixed weights inspired by the PDF.
    """
    if regions is None:
        regions = ['Centro', 'Norte', 'Sur', 'Oeste', 'Este']

    total_demand = float(inventario_df['demanda_anual_total'].sum())
    # weights chosen to reflect the PDF narrative (Centro ~50%, Norte ~20%, others split)
    weights = [0.50, 0.20, 0.12, 0.10, 0.08]
    weights = weights[:len(regions)]
    s = sum(weights)
    weights = [w / s for w in weights]

    return {r: total_demand * w for r, w in zip(regions, weights)}


def default_opening_costs(cds: List[str]) -> Dict[str, float]:
    base = [60000, 50000, 40000, 45000, 35000]
    return {cd: base[i % len(base)] for i, cd in enumerate(cds)}


def default_transport_costs(cds: List[str], regions: List[str]) -> Dict[str, Dict[str, float]]:
    # simple synthetic transport costs (USD per unit) by rough distance
    cost_map = {}
    for i, cd in enumerate(cds):
        cost_map[cd] = {}
        for j, r in enumerate(regions):
            # base cost increases with index difference (synthetic)
            cost_map[cd][r] = 0.5 + abs(i - j) * 0.05
    return cost_map


def build_and_solve(inventario_csv: str,
                    candidate_cds: List[str] = None,
                    regions: List[str] = None,
                    opening_costs: Dict[str, float] = None,
                    transport_costs: Dict[str, Dict[str, float]] = None,
                    capacities: Dict[str, float] = None,
                    max_open: int = None):
    if candidate_cds is None:
        candidate_cds = ['CD_Norte', 'CD_Centro', 'CD_Sur', 'CD_Oeste', 'CD_Este']
    if regions is None:
        regions = ['Centro', 'Norte', 'Sur', 'Oeste', 'Este']

    df = pd.read_csv(inventario_csv)
    demands = build_region_demands(df, regions)

    if opening_costs is None:
        opening_costs = default_opening_costs(candidate_cds)
    if transport_costs is None:
        transport_costs = default_transport_costs(candidate_cds, regions)

    total_demand = sum(demands.values())
    if capacities is None:
        # default capacity set so that any open CD can serve ~40% of total demand
        capacities = {cd: total_demand * 0.4 for cd in candidate_cds}

    # Build problem
    prob = pulp.LpProblem('CD_Location', pulp.LpMinimize)

    # Variables
    y = {cd: pulp.LpVariable(f'y_{cd}', cat='Binary') for cd in candidate_cds}
    x = {(cd, r): pulp.LpVariable(f'x_{cd}_{r}', lowBound=0, cat='Continuous')
         for cd in candidate_cds for r in regions}

    # Objective: opening cost + transport cost * flow
    # La función objetivo minimiza:
    #  - costos fijos de abrir cada centro (opening_costs * y_cd)
    #  - costos variables de transporte (c_cd_r * x_cd_r)
    prob += pulp.lpSum(opening_costs[cd] * y[cd] for cd in candidate_cds) + \
           pulp.lpSum(transport_costs[cd][r] * x[(cd, r)] for cd in candidate_cds for r in regions)

    # Constraints: meet demand
    # Restricción: la suma de las asignaciones desde todos los CDs hacia una región
    # debe cubrir la demanda de esa región.
    for r in regions:
        prob += pulp.lpSum(x[(cd, r)] for cd in candidate_cds) >= demands[r]

    # Capacity constraints and linking
    # Restricción de capacidad y 'linking': si y_cd = 0 (centro cerrado), entonces
    # no se pueden asignar flujos positivos desde ese CD. Si y_cd = 1, la suma de
    # flujos está limitada por la capacidad del centro.
    for cd in candidate_cds:
        prob += pulp.lpSum(x[(cd, r)] for r in regions) <= capacities[cd] * y[cd]

    # Optional limit on number of opens
    if max_open is not None:
        prob += pulp.lpSum(y[cd] for cd in candidate_cds) <= max_open

    # Solve
    solver = pulp.PULP_CBC_CMD(msg=False)
    prob.solve(solver)

    status = pulp.LpStatus[prob.status]

    solution = []
    for cd in candidate_cds:
        open_flag = int(pulp.value(y[cd]))
        allocated = {r: float(pulp.value(x[(cd, r)])) for r in regions}
        total_alloc = sum(allocated.values())
        solution.append({'center': cd, 'opened': open_flag, 'allocated_total': total_alloc, **allocated})

    sol_df = pd.DataFrame(solution)
    sol_df['status'] = status

    out_path = os.path.join('data', 'opt_network_solution.csv')
    sol_df.to_csv(out_path, index=False)

    return prob, sol_df


def main():
    csv_path = os.path.join('data', 'inventario_por_subcategoria.csv')
    if not os.path.exists(csv_path):
        print('Run pipeline_preprocs.py first to generate the inventory CSV.')
        return

    prob, sol_df = build_and_solve(csv_path)
    print('MILP solved. Status:', pulp.LpStatus[prob.status])
    print(sol_df)


if __name__ == '__main__':
    main()
