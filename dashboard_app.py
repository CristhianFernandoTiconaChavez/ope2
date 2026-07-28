import os
import io
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from simulator import compare_policies, policy_descriptions
from opt_network import build_and_solve
from models_inventory import eoq, total_cost_annual, safety_stock
try:
    import pulp
except Exception:
    pulp = None


st.set_page_config(page_title='Inventarios - Panel', layout='wide')

st.title('Panel de Inventarios: Modelos y Simulación')

CSV_PATH = './data/inventario_por_subcategoria.csv'

def load_inventory(path=CSV_PATH):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


df = load_inventory()

if df is None:
    st.warning('No se encontró `data/inventario_por_subcategoria.csv`. Ejecuta `python pipeline_preprocs.py` para generarlo.')
    st.markdown('Si ya lo generaste, asegúrate de ejecutar Streamlit desde la carpeta del proyecto y recargar esta página.')
    st.stop()

st.success(f'Datos cargados: {CSV_PATH} — {len(df)} filas')

with st.expander('Vista rápida del conjunto de datos'):
    st.dataframe(df.head(10))
    st.write('Columnas disponibles:', list(df.columns))

# Barra lateral de filtros y controles
st.sidebar.header('Filtros')

categories = sorted(df['category'].dropna().unique()) if 'category' in df.columns else []
selected_category = st.sidebar.selectbox('Filtrar por categoría', ['Todas'] + categories)

subcategories = []
if selected_category != 'Todas' and 'sub_category' in df.columns:
    subcategories = sorted(df[df['category'] == selected_category]['sub_category'].dropna().unique())
else:
    subcategories = sorted(df['sub_category'].dropna().unique()) if 'sub_category' in df.columns else []
selected_subcategory = st.sidebar.selectbox('Filtrar por subcategoría', ['Todas'] + subcategories)

abc_classes = []
if 'abc_class' in df.columns:
    abc_classes = sorted(df['abc_class'].dropna().unique())
selected_abc = st.sidebar.selectbox('Filtrar por clase ABC', ['Todas'] + abc_classes) if abc_classes else 'Todas'

st.sidebar.markdown('---')


# Aplicar filtros al dataframe
filtered_df = df.copy()
if selected_category != 'Todas':
    filtered_df = filtered_df[filtered_df['category'] == selected_category]
if selected_subcategory != 'Todas':
    filtered_df = filtered_df[filtered_df['sub_category'] == selected_subcategory]
if selected_abc != 'Todas':
    filtered_df = filtered_df[filtered_df['abc_class'] == selected_abc]

# Layout por pestañas: Resumen / Simulación / Optimización / Avanzado
tab_overview, tab_sim, tab_opt, tab_adv = st.tabs(['Resumen', 'Simulación', 'Optimización', 'Avanzado'])

with tab_overview:
    st.header('Resumen de inventario')
    # KPIs compactas
    kp1 = int(filtered_df['valor_total'].sum()) if 'valor_total' in filtered_df else 'N/D'
    kp2 = int(filtered_df['costo_total_eoq_usd'].sum()) if 'costo_total_eoq_usd' in filtered_df else 'N/D'
    kp3 = float(filtered_df['service_level'].mean()) if 'service_level' in filtered_df else 'N/D'
    col1, col2, col3 = st.columns(3)
    col1.metric('Valor inventario total (USD)', kp1)
    col2.metric('Costo anual estimado (EOQ)', kp2)
    col3.metric('Nivel de servicio promedio', f'{kp3:.2f}' if isinstance(kp3, float) else kp3)

    # ABC resumen
    if 'abc_class' in filtered_df.columns:
        st.subheader('Resumen ABC')
        abc_counts = filtered_df['abc_class'].value_counts().reindex(['A', 'B', 'C']).fillna(0).astype(int)
        cA, cB, cC = st.columns(3)
        cA.metric('Clase A', abc_counts.get('A', 0))
        cB.metric('Clase B', abc_counts.get('B', 0))
        cC.metric('Clase C', abc_counts.get('C', 0))

        if 'valor_total' in filtered_df.columns:
            fig, ax = plt.subplots(figsize=(6, 3))
            abc_value = filtered_df.groupby('abc_class')['valor_total'].sum().reindex(['A', 'B', 'C']).fillna(0)
            ax.bar(abc_value.index, abc_value.values, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.85)
            ax.set_title('Valor total por clase ABC')
            ax.set_ylabel('USD')
            st.pyplot(fig)

    # Top N tabla compacta
    st.subheader('Top N subcategorías por valor')
    top_n = st.slider('Top N (por valor)', min_value=5, max_value=100, value=20)
    cols_show = ['category', 'sub_category', 'abc_class', 'demanda_anual_total', 'costo_unitario_prom', 'valor_total', 'EOQ', 'ROP', 'safety_stock', 'service_level']
    existing = [c for c in cols_show if c in filtered_df.columns]
    st.dataframe(filtered_df.sort_values('valor_total', ascending=False).head(top_n)[existing])

    st.markdown('---')
    st.markdown('Expande las pestañas de Simulación y Optimización para más detalles.')

st.markdown('---')
with tab_sim:
    st.header('Simulación Monte Carlo')
    # Controles de simulación dentro de la pestaña
    policy_label = st.selectbox('Política de inventario', ['EOQ', 'EOQ + ROP', 'EPQ'])
    policy = 'EOQ_ROP' if policy_label == 'EOQ + ROP' else policy_label
    st.markdown(policy_descriptions(policy))

    service_level = st.slider('Nivel de servicio', 0.80, 0.99, 0.95, 0.01)
    use_abc_service = False
    if 'service_level' in df.columns:
        use_abc_service = st.checkbox('Usar niveles de servicio ABC por clase', value=True)

    n_sim = st.slider('Simulaciones por ítem', 10, 500, 100, 10)
    sample_n = st.slider('Número de subcategorías a simular', 1, min(50, max(1, len(filtered_df))), 5, 1)

    if st.button('Ejecutar simulación'):
        with st.spinner('Ejecutando simulación...'):
            res = compare_policies(
                filtered_df,
                policy=policy,
                service_level=service_level,
                use_abc_service=use_abc_service,
                n_sim=n_sim,
                sample_n=sample_n
            )

            st.subheader('Resultados de simulación (resumen)')
            # Mostrar solo columnas resumen si existen
            summary_cols = [c for c in ['sub_category', 'fill_rate_mean', 'lost_sales_mean', 'total_cost_mean'] if c in res.columns]
            st.dataframe(res[summary_cols])

            # KPIs agregadas
            kcols = []
            if 'fill_rate_mean' in res.columns:
                kcols.append(('Tasa de servicio promedio', f"{res['fill_rate_mean'].mean():.2f}"))
            if 'lost_sales_mean' in res.columns:
                kcols.append(('Ventas perdidas promedio', f"{res['lost_sales_mean'].mean():.1f}"))
            if 'total_cost_mean' in res.columns:
                kcols.append(('Costo medio por subcat. (USD)', f"{res['total_cost_mean'].mean():,.0f}"))

            if kcols:
                cols_kpi = st.columns(len(kcols))
                for col_w, kv in zip(cols_kpi, kcols):
                    col_w.metric(kv[0], kv[1])

            # Gráficos: Fill rate y lost sales
            if 'fill_rate_mean' in res.columns:
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.bar(res['sub_category'], res['fill_rate_mean'], yerr=res.get('fill_rate_std'), color='#4C72B0', alpha=0.85)
                ax.set_title('Tasa de servicio promedio por subcategoría (muestra)')
                ax.set_ylabel('Tasa de servicio')
                ax.set_xticklabels(res['sub_category'], rotation=45, ha='right')
                st.pyplot(fig)

            if 'lost_sales_mean' in res.columns:
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.bar(res['sub_category'], res['lost_sales_mean'], color='#C44E52', alpha=0.85)
                ax.set_title('Ventas perdidas promedio por subcategoría (muestra)')
                ax.set_ylabel('Unidades no satisfechas')
                ax.set_xticklabels(res['sub_category'], rotation=45, ha='right')
                st.pyplot(fig)

            # Distribución de costos si existe
            if 'total_cost_mean' in res.columns:
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.hist(res['total_cost_mean'].dropna(), bins=20, color='#7F7F7F', alpha=0.9)
                ax.set_title('Distribución de costo medio por subcategoría')
                ax.set_xlabel('Costo (USD)')
                st.pyplot(fig)

            st.markdown('**Descargar resultados**')
            csv_buf = io.StringIO()
            res.to_csv(csv_buf, index=False)
            st.download_button('Descargar CSV de resultados', data=csv_buf.getvalue(), file_name='sim_results.csv', mime='text/csv')

            st.success('Simulación completada')

with st.expander('Fórmulas y metodología'):
    st.markdown('''
    - **EOQ** = `sqrt(2 * D * S / H)`
    - **EPQ** = `sqrt((2 * D * S) / (H * (1 - d/p)))`
    - **Safety stock** = `z * sqrt(LT * σ_d² + d_mean² * σ_LT²)`
    - **ROP** = `demanda durante el lead time + safety stock`

    Donde:
    - `D` es la demanda anual.
    - `S` es el costo por pedido.
    - `H` es el costo de mantener una unidad en inventario.
    - `LT` es el tiempo de entrega.
    - `z` depende del nivel de servicio elegido.
    ''')

with tab_opt:
    st.header('Optimización de red (MILP)')
    if st.button('Resolver MILP'):
        with st.spinner('Construyendo y resolviendo MILP...'):
            try:
                prob, sol_df = build_and_solve(CSV_PATH)
                status_msg = pulp.LpStatus[prob.status] if pulp is not None else f'Estado {prob.status}'
                st.success(f'Estado del solver: {status_msg}')
                st.subheader('Solución MILP (resumen)')
                st.dataframe(sol_df)

                csv_buf = io.StringIO()
                sol_df.to_csv(csv_buf, index=False)
                st.download_button('Descargar solución MILP', data=csv_buf.getvalue(), file_name='opt_network_solution.csv', mime='text/csv')
            except Exception as e:
                st.error(f'Error al ejecutar MILP: {e}')

    with st.expander('Ver solución MILP previa (si existe)'):
        sol_path = './data/opt_network_solution.csv'
        if os.path.exists(sol_path):
            st.write('Cargando', sol_path)
            st.dataframe(pd.read_csv(sol_path))
        else:
            st.info('No se encontró una solución previa. Usa "Resolver MILP" para generar una.')

    # Visualizaciones adicionales para la optimización
    try:
        if 'sol_df' in locals() and not sol_df.empty:
            # Bars: allocated_total por centro
            if 'allocated_total' in sol_df.columns:
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.bar(sol_df['center'], sol_df['allocated_total'], color='#2ca02c', alpha=0.9)
                ax.set_title('Demanda asignada por centro')
                ax.set_ylabel('Unidades asignadas')
                ax.set_xticklabels(sol_df['center'], rotation=45, ha='right')
                st.pyplot(fig)

            # Pie: abiertos vs cerrados
            if 'opened' in sol_df.columns:
                opened = int(sol_df['opened'].sum())
                closed = len(sol_df) - opened
                fig, ax = plt.subplots(figsize=(4, 3))
                ax.pie([opened, closed], labels=[f'Abiertos ({opened})', f'Cerrados ({closed})'], autopct='%1.0f%%', colors=['#1f77b4', '#dddddd'])
                ax.set_title('Centros abiertos vs cerrados')
                st.pyplot(fig)

            # Stacked allocations por región si existen columnas de regiones
            region_cols = [c for c in sol_df.columns if c not in ('center', 'opened', 'allocated_total', 'status')]
            if region_cols:
                alloc_df = sol_df.set_index('center')[region_cols]
                fig, ax = plt.subplots(figsize=(8, 3))
                alloc_df.plot(kind='bar', stacked=True, ax=ax)
                ax.set_title('Asignación por región (apilada)')
                ax.set_ylabel('Unidades')
                st.pyplot(fig)
    except Exception:
        pass

with tab_adv:
    st.header('Análisis de sensibilidad (costos y niveles de servicio)')
    with st.expander('Configuración rápida de sensibilidad'):
        st.markdown('Ajusta multiplicador de costo de mantenimiento (H) y nivel de servicio global para ver impacto en costo total agregado.')
        sample_top = st.number_input('Número de subcategorías a incluir (Top por valor)', min_value=5, max_value=500, value=50)
        S_input = st.number_input('Costo por pedido S (USD)', value=50.0)
        h_min, h_max = st.slider('Multiplicador H (rango)', 0.5, 2.0, (0.8, 1.2), 0.05)
        n_h = st.number_input('Puntos en H', min_value=3, max_value=25, value=5)
        sl_min, sl_max = st.slider('Nivel de servicio (rango)', 0.90, 0.99, (0.92, 0.98), 0.01)
        n_sl = st.number_input('Puntos en nivel de servicio', min_value=2, max_value=20, value=5)

    if st.button('Ejecutar análisis de sensibilidad'):
        with st.spinner('Corriendo sensibilidad...'):
            try:
                # prepare sample
                df_sorted = df.sort_values('valor_total', ascending=False).head(int(sample_top)).copy()
                hs = np.linspace(h_min, h_max, int(n_h))
                sls = np.linspace(sl_min, sl_max, int(n_sl))

                results = []
                for h_mult in hs:
                    for sl in sls:
                        total_cost = 0.0
                        total_ss = 0.0
                        for _, row in df_sorted.iterrows():
                            D = float(row['demanda_anual_total'])
                            H0 = float(row.get('H', row.get('costo_unitario_prom', 0.0)))
                            H = H0 * float(h_mult)
                            Q = eoq(D, S_input, H)
                            # prevent degenerate Q
                            if Q <= 0:
                                continue
                            base_cost = total_cost_annual(D, Q, S_input, H)
                            # safety stock (daily demand / std available in pipeline)
                            d_mean_day = float(row.get('demanda_diaria', D / 365.0))
                            d_std_day = float(row.get('demanda_diaria_std', max(1.0, np.sqrt(d_mean_day))))
                            ss = safety_stock(sl, d_mean_day, d_std_day, 7, 2)
                            holding_ss = ss * H
                            total_cost += base_cost + holding_ss
                            total_ss += ss

                        results.append({'h_mult': float(h_mult), 'service_level': float(sl), 'total_cost': float(total_cost), 'avg_ss': float(total_ss / len(df_sorted))})

                res_df = pd.DataFrame(results)
                st.subheader('Resumen sensibilidad')
                st.dataframe(res_df.sort_values(['h_mult', 'service_level']).head(50))

                pivot = res_df.pivot(index='h_mult', columns='service_level', values='total_cost')
                fig, ax = plt.subplots(figsize=(8, 5))
                cax = ax.imshow(pivot.values, aspect='auto', origin='lower', cmap='viridis')
                ax.set_xticks(range(len(pivot.columns)))
                ax.set_xticklabels([f'{x:.2f}' for x in pivot.columns], rotation=45)
                ax.set_yticks(range(len(pivot.index)))
                ax.set_yticklabels([f'{x:.2f}' for x in pivot.index])
                ax.set_xlabel('Nivel de servicio')
                ax.set_ylabel('Multiplicador H')
                fig.colorbar(cax, label='Costo total (USD)')
                st.pyplot(fig)

                csv_buf = io.StringIO()
                res_df.to_csv(csv_buf, index=False)
                st.download_button('Descargar resultados de sensibilidad (CSV)', data=csv_buf.getvalue(), file_name='sensibilidad_resultados.csv', mime='text/csv')
            except Exception as e:
                st.error(f'Error en sensibilidad: {e}')

st.markdown('---')
