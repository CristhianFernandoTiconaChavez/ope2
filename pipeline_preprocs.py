import os
import numpy as np
import pandas as pd
from general_defs import eliminar_archivos, contar_nulos, imputacion_nulos
from general_defs import graf_valores_nulos, graf_distro_num
from models_inventory import eoq, epq, safety_stock, rop, abc_classification, service_level_for_class

TASA_CAMBIO_USD = 83.5

ruta_csv = './data/'
ruta_graf = './graphics/'

# archivo_csv = os.path.join(ruta_csv, "BigBasket_products.csv")
# df = pd.read_csv(archivo_csv, encoding="utf-8")

url = "https://raw.githubusercontent.com/Uve-Lizarro/Datasets/refs/heads/main/BigBasket_products.csv"
df = pd.read_csv(url)

cols_num = ["sale_price", "market_price", "rating"]
cols_cat = ["product", "category", "sub_category", "brand", "type", "description"]

if __name__ == '__main__':
    eliminar_archivos(ruta_graf, "p1_")
    
    graf_valores_nulos(df, "p1_valores_nulos_pre", ruta_graf)
    print(contar_nulos(df))
    
    df = imputacion_nulos(df, ['rating', 'description', 'product', 'brand'])
    graf_valores_nulos(df, "p1_valores_nulos_post", ruta_graf)
    
    df = df[(df['sale_price'] > 0) & (df['market_price'] > 0)].copy()
    
    df['sale_price_usd'] = (df['sale_price'] / TASA_CAMBIO_USD).round(2)
    df['market_price_usd'] = (df['market_price'] / TASA_CAMBIO_USD).round(2)
    
    cols_num_extendidas = cols_num + ["sale_price_usd", "market_price_usd"]
    graf_distro_num(df, cols_num_extendidas, "p1_distro_num", ruta_graf)
    
    # Supuestos y parámetros por defecto (pueden ajustarse)
    S = 50.0  # costo por pedido (USD)
    TASA_MANTENIMIENTO = 0.20  # porcentaje H = 20% del costo unitario
    FACTOR_PRODUCCION = 1.5  # ratio para tasa de producción p (p = D * FACTOR_PRODUCCION)
    
    np.random.seed(42)
    df['demanda_sku'] = (df['rating'] * 500 + np.random.randint(100, 2000, size=len(df))).astype(int)
    
    inventario_df = df.groupby(['category', 'sub_category']).agg(
        cant_skus=('product', 'count'), 
        demanda_anual_total=('demanda_sku', 'sum'), 
        costo_unitario_prom=('sale_price_usd', 'mean')
    ).reset_index()
    
    # Cálculo de parámetros de inventario:
    # H: holding cost por unidad/año = tasa_mant * costo_unitario
    inventario_df['H'] = (inventario_df['costo_unitario_prom'] * TASA_MANTENIMIENTO).round(2)

    # EOQ clásico aplicado por subcategoría
    inventario_df['EOQ'] = np.sqrt((2 * inventario_df['demanda_anual_total'] * S) / inventario_df['H']).round(0).astype(int)
    inventario_df['pedidos_al_anio_eoq'] = (inventario_df['demanda_anual_total'] / inventario_df['EOQ']).round(1)
    inventario_df['dias_entre_pedidos_eoq'] = (365 / inventario_df['pedidos_al_anio_eoq']).round(1)
    
    inventario_df['costo_total_eoq_usd'] = (
        (inventario_df['demanda_anual_total'] / inventario_df['EOQ']) * S + 
        (inventario_df['EOQ'] / 2) * inventario_df['H']
    ).round(2)
    
    # Parámetro p (producción) y EPQ
    inventario_df['tasa_produccion_p'] = (inventario_df['demanda_anual_total'] * FACTOR_PRODUCCION).round(0)

    d_sobre_p = inventario_df['demanda_anual_total'] / inventario_df['tasa_produccion_p']

    # EPQ: EOQ corregido cuando la recepción/producción es gradual
    inventario_df['EPQ'] = np.sqrt(
        (2 * inventario_df['demanda_anual_total'] * S) / (inventario_df['H'] * (1 - d_sobre_p))
    ).round(0).astype(int)
    
    inventario_df['tandas_produccion_epq'] = (inventario_df['demanda_anual_total'] / inventario_df['EPQ']).round(1)
    inventario_df['dias_entre_tandas_epq'] = (365 / inventario_df['tandas_produccion_epq']).round(1)
    
    inv_max_epq = inventario_df['EPQ'] * (1 - d_sobre_p)
    
    inventario_df['costo_total_epq_usd'] = (
        (inventario_df['demanda_anual_total'] / inventario_df['EPQ']) * S + 
        (inv_max_epq / 2) * inventario_df['H']
    ).round(2)
    
    # Valor total (para clasificación ABC)
    inventario_df['valor_total'] = (inventario_df['demanda_anual_total'] * inventario_df['costo_unitario_prom']).round(2)
    inventario_df = abc_classification(inventario_df, value_col='valor_total')

    # Mapear niveles de servicio por clase ABC (A: alto, B: medio, C: bajo)
    inventario_df['service_level'] = inventario_df['abc_class'].apply(service_level_for_class)

    # Datos para cálculos de seguridad: demanda diaria y su desviación (aprox.)
    inventario_df['demanda_diaria'] = (inventario_df['demanda_anual_total'] / 365.0)
    inventario_df['demanda_diaria_std'] = np.sqrt(inventario_df['demanda_diaria'])

    # Calcular safety stock y ROP por subcategoría usando funciones de models_inventory
    inventario_df['safety_stock'] = inventario_df.apply(
        lambda row: int(round(safety_stock(
            row['service_level'],
            row['demanda_diaria'],
            row['demanda_diaria_std'],
            7,  # lead time medio en días (supuesto)
            2   # desviación del lead time en días (supuesto)
        ))), axis=1
    )

    inventario_df['ROP'] = inventario_df.apply(
        lambda row: int(round(rop(row['demanda_diaria'], 7, row['safety_stock']))), axis=1
    )
    
    cols_resumen = [
        'category', 'sub_category', 'demanda_anual_total', 
        'EOQ', 'costo_total_eoq_usd', 
        'EPQ', 'costo_total_epq_usd'
    ]
    print(inventario_df[cols_resumen].head(10))
    
    archivo_csv_salida = os.path.join(ruta_csv, "inventario_por_subcategoria.csv")
    inventario_df.to_csv(archivo_csv_salida, index=False, encoding="utf-8")
    print(f"\nArchivo exportado en: {archivo_csv_salida}")