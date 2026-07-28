import os
import math
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer
from scipy.stats import mstats, boxcox
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, MaxAbsScaler, PowerTransformer
from category_encoders import TargetEncoder
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    silhouette_score, davies_bouldin_score
)
from sklearn.base import clone
from dataclasses import dataclass

from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

def eliminar_archivos(ruta, prefijo):
    archivos_eliminados = 0
    
    if not os.path.exists(ruta):
        print(f"La ruta no existe: {ruta}")
        return
        
    with os.scandir(ruta) as entradas:
        for entrada in entradas:
            if entrada.is_file() and entrada.name.startswith(prefijo):
                try:
                    os.remove(entrada.path)
                    archivos_eliminados += 1
                except (FileNotFoundError, PermissionError) as e:
                    print(f"No se pudo eliminar {entrada.name}: {e}")
            
    if archivos_eliminados > 0:
        print(f"Se eliminaron {archivos_eliminados} archivos: {ruta}")
    else:
        print(f"No se encontraron archivos en: {ruta}")

def contar_nulos(df: pd.DataFrame) -> pd.DataFrame:
    total_filas = len(df)
    
    if total_filas == 0:
        return "El DataFrame está vacío."

    nulos_abs = df.isnull().sum()
    
    ceros_abs = df.apply(lambda col: (
        (col == 0) & 
        (col.notnull()) & 
        (col.apply(lambda x: not isinstance(x, bool)))
    ).sum())
    
    df_ceros_nulos = pd.DataFrame({
        'valores_cero': ceros_abs,
        'valores_cero_pct': (ceros_abs / total_filas * 100).round(2),
        'nulos_abs': nulos_abs,
        'nulos_pct': (nulos_abs / total_filas * 100).round(2)
    }).sort_values('nulos_pct', ascending=False)
    
    return df_ceros_nulos.to_string()

def imputacion_nulos(df: pd.DataFrame, cols_target) -> pd.DataFrame:
    missing_cols = set(cols_target) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Las siguientes columnas no existen en el DataFrame: {list(missing_cols)}")
    
    cols_con_nulos = [col for col in cols_target if df[col].hasnans]
    if not cols_con_nulos:
        return df
    
    df_copy = df.copy()
    
    cols_subset = df_copy[cols_con_nulos]
    num_cols = cols_subset.select_dtypes(include=[np.number]).columns
    cat_cols = cols_subset.select_dtypes(exclude=[np.number]).columns
    
    if not num_cols.empty:
        df_copy[num_cols] = KNNImputer(n_neighbors=5).fit_transform(df_copy[num_cols])
        
    if not cat_cols.empty:
        df_copy[cat_cols] = SimpleImputer(strategy='most_frequent').fit_transform(df_copy[cat_cols])
        
    return df_copy

def transformacion_num(df: pd.DataFrame, cols, cols_omitir, metodo) -> pd.DataFrame:
    df = df.copy()
    
    if cols_omitir is None:
        cols_omitir = []
    
    cols_validas = [col for col in cols if col in df.columns and col not in cols_omitir]
    if not cols_validas:
        return df
        
    met = metodo.lower()
    
    if met in ['yj', 'yeojohnson']:
        pt = PowerTransformer(method='yeo-johnson')
        valores_transformados = pt.fit_transform(df[cols_validas])
        nuevas_cols = [f"{col}_yj" for col in cols_validas]
        df[nuevas_cols] = valores_transformados
    
    elif met in ['log', 'logaritmica', 'logaritmo']:
        nuevas_cols = [f"{col}_log" for col in cols_validas]
        df[nuevas_cols] = np.log1p(df[cols_validas])
    
    elif met in ['sqrt', 'raiz_cuadrada']:
        nuevas_cols = [f"{col}_sqrt" for col in cols_validas]
        df[nuevas_cols] = np.sqrt(df[cols_validas])
        
    elif met in ['bx', 'boxcox']:
        if (df[cols_validas] <= 0).any().any():
            columnas_con_error = df[cols_validas].columns[(df[cols_validas] <= 0).any()].tolist()
            raise ValueError(f"Existen ceros o negativos: {columnas_con_error}. Usa 'yeojohnson'.")
            
        for col in cols_validas:
            df[f"{col}_boxcox"], _ = boxcox(df[col])
    
    elif met in ['ninguna', 'none']:
        nuevas_cols = [f"{col}_orig" for col in cols_validas]
        df[nuevas_cols] = df[cols_validas].values
        
    else:
        raise ValueError(f"Transformación '{metodo}' no reconocida.")
    
    return df

def tratamiento_outliers(df: pd.DataFrame, cols, cols_omitir, metodo, limites=(0.01, 0.005)) -> pd.DataFrame:
    df = df.copy()
    
    if cols_omitir is None:
        cols_omitir = []
        
    cols_validas = [col for col in cols if col in df.columns and col not in cols_omitir]
    if not cols_validas:
        return df
        
    met = metodo.lower()
    
    if met in ['win', 'winsorize', 'winsorizacion']:
        for col in cols_validas:
            df[f"{col}_win"] = mstats.winsorize(df[col].values, limits=limites)

    elif met in ['trimming', 'recorte']:
        p_inf = np.percentile(df[cols_validas], limites[0] * 100, axis=0)
        p_sup = np.percentile(df[cols_validas], (1 - limites[1]) * 100, axis=0)
        
        datos_recortados = df[cols_validas].values.astype(float)
        
        outliers_mask = (datos_recortados < p_inf) | (datos_recortados > p_sup)
        
        datos_recortados[outliers_mask] = np.nan
        
        nuevas_cols = [f"{col}_trim" for col in cols_validas]
        df[nuevas_cols] = datos_recortados
    
    elif met in ['quartiles', 'qr', 'iqr_capping', 'iqr']:
        q1 = np.percentile(df[cols_validas], 25, axis=0)
        q3 = np.percentile(df[cols_validas], 75, axis=0)
        iqr = q3 - q1
        
        lim_inf = q1 - 1.5 * iqr
        lim_sup = q3 + 1.5 * iqr
        
        nuevas_cols = [f"{col}_iqr" for col in cols_validas]
        df[nuevas_cols] = np.clip(df[cols_validas], lim_inf, lim_sup, axis=1)
    
    elif met in ['none', 'ninguno']:
        nuevas_cols = [f"{col}_raw" for col in cols_validas]
        df[nuevas_cols] = df[cols_validas].values
        
    else:
        raise ValueError(f"Método '{metodo}' no reconocido.")
    
    return df

def codificacion_cat(df: pd.DataFrame, cols_cod_onehot, cols_cod_label, cols_cod_target, target_cols) -> pd.DataFrame:
    df = df.copy()
    
    target_cols_list = [target_cols] if isinstance(target_cols, str) else list(target_cols)

    cols_onehot = cols_cod_onehot or []
    cols_label = cols_cod_label or []
    cols_target = cols_cod_target or []

    cols_onehot_validas = [c for c in cols_onehot if c in df.columns]
    if cols_onehot_validas:
        df = pd.get_dummies(df, columns=cols_onehot_validas, drop_first=True, dtype='int8')
    
    for col in cols_label:
        if col in df.columns:
            df[f"{col}_codL"] = df[col].astype('category').cat.codes
    
    cols_target_validas = [c for c in cols_target if c in df.columns]
    if cols_target_validas:
        es_multitarget = len(target_cols_list) > 1
        
        for t_col in target_cols_list:
            if t_col in df.columns:
                sufijo = f"_codT_{t_col}" if es_multitarget else "_codT"
                nuevas_cols_te = [f"{c}{sufijo}" for c in cols_target_validas]
                
                te = TargetEncoder(cols=cols_target_validas, smoothing=15.0)
                
                df[nuevas_cols_te] = te.fit_transform(
                    df[cols_target_validas], 
                    df[t_col]
                )
    
    return df

def normalizar_datos(df: pd.DataFrame, cols_estandarizar, target_col, metodo) -> pd.DataFrame:
    df = df.copy()
    
    if isinstance(target_col, (str, int)):
        target_set = {target_col}
    else:
        target_set = set(target_col)
    
    cols_existentes = set(df.columns)
    features_a_escalar = [col for col in cols_estandarizar 
                          if col in cols_existentes and col not in target_set]
    
    if not features_a_escalar:
        return df
        
    met = metodo.lower()
    
    if met in ['std', 'standard', 'zscore', 'estandar']:
        scaler = StandardScaler()
        sufijo = 'std'
        
    elif met in ['robust', 'robusto']:
        scaler = RobustScaler()
        sufijo = 'robust'
        
    elif met in ['minmax', 'normalizacion']:
        scaler = MinMaxScaler()
        sufijo = 'minmax'
        
    elif met in ['abs', 'maxabs', 'max_absoluto']:
        scaler = MaxAbsScaler()
        sufijo = 'maxabs'
        
    else:
        raise ValueError(
            f"Método '{metodo}' no reconocido. "
            f"Opciones válidas: 'standard', 'robust', 'minmax', 'maxabs'"
        )
    datos_escalados = scaler.fit_transform(df[features_a_escalar])
    nuevas_columnas_out = [f"{col}_{sufijo}" for col in features_a_escalar]
    df[nuevas_columnas_out] = datos_escalados
    
    return df

def graf_valores_nulos(df, nombre_archivo, ruta, sw_exp=True):
    if not os.path.exists(ruta):
        os.makedirs(ruta)
    
    nulos_pct = (df.isnull().sum() / len(df)) * 100
    nulos_pct = nulos_pct[nulos_pct > 0].sort_values(ascending=False)
    
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 12))
    
    sns.barplot(x=nulos_pct.values, y=nulos_pct.index, ax=axes[0], palette="flare", hue=nulos_pct.index, legend=False)
    axes[0].set_title("Porcentaje de Valores Nulos por Variable", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Porcentaje (%)")
    axes[0].set_ylabel("Variables")
    for i, v in enumerate(nulos_pct.values):
        axes[0].text(v + 0.5, i, f"{v:.1f}%", va="center", fontweight="bold")

    sns.heatmap(df.isnull(), cmap="viridis", cbar=False, yticklabels=False, ax=axes[1])
    axes[1].set_title("Mapa de Calor de Vacíos (Líneas amarillas = Nulos)", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Variables")
    
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    
    if sw_exp:
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Gráfico guardado en: {ruta_guardado}")
    else:
        plt.show()
        
    plt.close()

def graf_distro_num(df, cols_num, nombre_archivo, ruta, sw_exp=True):
    if not os.path.exists(ruta):
        os.makedirs(ruta)
    
    sns.set_theme(style="whitegrid")
    
    num_cols = len(cols_num)
    ncols = 2   
    nrows = math.ceil(num_cols / ncols)

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 5 * nrows))
    axes = axes.flatten()
    
    for i, col in enumerate(cols_num):
        sns.histplot(data=df, x=col, kde=True, ax=axes[i], color="teal", alpha=0.6)
        axes[i].set_title(f'Distribución de {col}', fontsize=15, fontweight='bold', pad=10)
        axes[i].set_xlabel('')
        axes[i].set_ylabel('Frecuencia')
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    
    plt.tight_layout()
    
    if sw_exp:
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Gráfico guardado en: {ruta_guardado}")
    else:
        plt.show()
    
    plt.close()
        
def graf_distro_cat(df, cols_cat, nombre_archivo, ruta, sw_exp=True):
    if not os.path.exists(ruta):
        os.makedirs(ruta)
    
    sns.set_theme(style="whitegrid")
    
    num_cols = len(cols_cat)
    ncols = 2
    nrows = math.ceil(num_cols / ncols)
    
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(16, 6 * nrows))
    axes = axes.flatten()

    for i, col in enumerate(cols_cat):
        counts = df[col].value_counts()
        
        sns.countplot(data=df, x=col, ax=axes[i], order=counts.index, hue=col, palette="viridis", legend=False)
        
        axes[i].set_title(f'Distribución de {col.replace("_", " ").capitalize()}', 
                          fontsize=15, fontweight='bold', pad=10)
        axes[i].set_xlabel('')
        axes[i].set_ylabel('Cantidad de Registros')
        
        rotation = 45 if len(counts) < 10 else 75
        axes[i].tick_params(axis='x', rotation=rotation)

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    
    plt.tight_layout()
    
    if sw_exp:
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Gráfico guardado en: {ruta_guardado}")
    else:
        plt.show()
    
    plt.close()

def graf_matriz_corr(df, nombre_archivo, ruta, sw_exp=True):
    if not os.path.exists(ruta):
        os.makedirs(ruta)
    
    df_num = df.select_dtypes(include=[np.number])
    
    if df_num.empty:
        print("Error: El DataFrame no contiene variables numéricas para correlacionar.")
        return
        
    corr_matrix = df_num.corr()

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(
        corr_matrix, mask=mask, cmap="coolwarm", vmax=1, vmin=-1, center=0,
        annot=True, fmt=".2f", square=True, linewidths=.5, cbar_kws={"shrink": .8}, ax=ax
    )

    ax.set_title("Matriz de Correlación", fontsize=16, fontweight='bold', pad=20)
    
    plt.xticks(rotation=90, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()

    if sw_exp:
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Grafico guardado en: {ruta_guardado}")
    else:        
        plt.show()
        
    plt.close()

def graf_compar_trns_trnsouts(df, cols_trnf, cols_trnf_outs, nombre_archivo, ruta, sw_exp=True):
    if not os.path.exists(ruta):
        os.makedirs(ruta)
    
    sns.set_theme(style="whitegrid")
    
    ncols = 2
    nrows_total = math.ceil(len(cols_trnf) / ncols)

    fig, axes = plt.subplots(nrows=nrows_total, ncols=ncols, figsize=(18, 5 * nrows_total))
    if nrows_total == 1 and ncols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
        
    paleta_colores = [("skyblue", "orange"), ("lightgreen", "red"), ("teal", "purple"), ("coral", "brown")]

    idx_ax = 0
    for i, (col_trnf, col_out) in enumerate(zip(cols_trnf, cols_trnf_outs)):
        ax = axes[idx_ax]
        colors = paleta_colores[i % len(paleta_colores)]
        
        if col_trnf in df.columns and col_out in df.columns:
            sufijo_out = col_out.replace(col_trnf, "").strip("_")
            
            if "_" in col_trnf:
                nombre_base = col_trnf.rsplit("_", 1)[0]
                sufijo_trnf = col_trnf.rsplit("_", 1)[1]
            else:
                nombre_base = col_trnf
                sufijo_trnf = "trnf"

            sns.histplot(df[col_trnf], color=colors[0], 
                         label=f"Solo {sufijo_trnf.upper()}", 
                         kde=True, ax=ax, element="step", alpha=0.8)
            
            sns.histplot(df[col_out], color=colors[1], 
                         label=f"{sufijo_trnf.upper()} + {sufijo_out.upper()}", 
                         kde=True, ax=ax, element="step", alpha=0.5)
            
            ax.set_title(f"Variable: {nombre_base}", fontsize=13, fontweight='bold')
            ax.legend()
        else:
            faltantes = [c for c in [col_trnf, col_out] if c not in df.columns]
            ax.set_title(f"Faltan columnas: {', '.join(faltantes)}", color="red", fontsize=11)
        
        idx_ax += 1

    while idx_ax < nrows_total * ncols:
        fig.delaxes(axes[idx_ax])
        idx_ax += 1

    plt.tight_layout()
    
    if sw_exp:
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Gráfico guardado en: {ruta_guardado}")
    else:
        plt.show()
    
    plt.close()
    
def graf_segmentacion(df, cols_cat, targets_num, nombre_archivo, ruta, sw_exp=True):
    if not os.path.exists(ruta):
        os.makedirs(ruta)
    
    sns.set_theme(style="whitegrid")
    
    combinaciones = [(num, cat) for num in targets_num for cat in cols_cat]
    total_graficos = len(combinaciones)
    
    if total_graficos == 0:
        print("Error: Debes proporcionar al menos una columna numérica y una categórica.")
        return

    ncols = 2
    nrows = math.ceil(total_graficos / ncols)
    
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(18, 5 * nrows))
    axes = axes.flatten() if total_graficos > 1 else [axes]
    
    for i, (num_col, cat_col) in enumerate(combinaciones):
        ax = axes[i]
        
        if num_col in df.columns and cat_col in df.columns:
            sns.histplot(
                data=df, x=num_col, hue=cat_col, kde=True, ax=ax, 
                element="step", palette="viridis", multiple="stack"
            )
            
            ax.set_title(f'{num_col} segmentado por {cat_col.capitalize()}', fontsize=13, fontweight='bold')
            ax.set_xlabel(f'{num_col}')
        else:
            ax.set_title(f"Faltan columnas: {num_col} o {cat_col}", color="red")
            
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
        
    plt.tight_layout()
    
    if sw_exp:
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Gráfico guardado en: {ruta_guardado}")
    else:
        plt.show()
        
    plt.close()

def graf_segmentacion_2d(df, modelos_entrenados, var_x, var_y, nombre_archivo, ruta, sw_exp=True):
    if not modelos_entrenados:
        print("Error: El diccionario de modelos entrenados está vacío.")
        return
        
    if isinstance(var_x, str): var_x = [var_x]
    if isinstance(var_y, str): var_y = [var_y]

    for v in var_x + var_y:
        if v not in df.columns:
            print(f"Error: La variable '{v}' no existe en el DataFrame.")
            return

    nombres_modelos = list(modelos_entrenados.keys())
    n_modelos = len(nombres_modelos)
    
    combinaciones = [(x, y) for x in var_x for y in var_y]
    n_filas = len(combinaciones)

    fig, axes = plt.subplots(n_filas, 3, figsize=(18, 4.5 * n_filas), sharex=False, sharey=False)
    fig.suptitle('Análisis Multivariante de Segmentación de Clústeres', 
                 fontsize=14, fontweight='bold', y=1.01)

    if n_filas == 1:
        axes = np.expand_dims(axes, axis=0)

    colores_vivos = ['#E63946', '#F4A261', '#2A9D8F', '#457B9D', '#1D3557', 
                     '#9B5DE5', '#F15BB5', '#00F5D4', '#00BBF9', '#FFEE32']

    for idx_fila, (v_x, v_y) in enumerate(combinaciones):
        x_data = df[v_x].values
        y_data = df[v_y].values
        
        for idx_col in range(3):
            ax = axes[idx_fila, idx_col]
            
            if idx_col >= n_modelos:
                ax.axis('off')
                continue
                
            nombre = nombres_modelos[idx_col]
            mod = modelos_entrenados[nombre]
            etiquetas = mod.labels_predichas_
            n_clusters = mod.metricas.n_clusters
            
            # Obtener los identificadores únicos de clúster ordenados (ej. [0, 1, 2, 3, 4])
            # Excluimos el ruido (-1) para graficarlo al final con su propio estilo
            clusters_unicos = sorted([c for c in set(etiquetas) if c != -1])
            
            # USAMOS UN BUCLE PARA GRAFICAR CLÚSTER POR CLÚSTER (Permite armar el cuadro de leyenda)
            for idx_c, c_id in enumerate(clusters_unicos):
                mask = (etiquetas == c_id)
                
                # Asignación de color: si supera nuestra lista base, usa la paleta extendida tab20
                if idx_c < len(colores_vivos):
                    color_actual = colores_vivos[idx_c]
                else:
                    color_actual = plt.cm.tab20(idx_c % 20)
                
                ax.scatter(x_data[mask], y_data[mask], color=color_actual, 
                           s=30, alpha=0.7, edgecolors='none', label=f'Clúster {c_id}')
            
            # Tratamiento especial para los puntos de Ruido (-1) en DBSCAN
            if "dbscan" in nombre.lower() and -1 in etiquetas:
                ruido_mask = (etiquetas == -1)
                ax.scatter(x_data[ruido_mask], y_data[ruido_mask], c='#4A4A4A', 
                           marker='x', s=35, alpha=0.8, label='Ruido (-1)')

            # CONFIGURACIÓN DEL CUADRO DE LEYENDA (El pequeño cuadro identificador)
            # 'best' busca automáticamente la esquina del gráfico que esté más vacía
            ax.legend(loc='best', fontsize=8, frameon=True, facecolor='white', edgecolor='#D3D3D3')

            if idx_fila == 0:
                ax.set_title(f"{nombre}\n({n_clusters} Clústeres)", fontsize=11, fontweight='semibold')
            else:
                ax.set_title(f"({n_clusters} Clústeres)", fontsize=10, style='italic')
                
            ax.set_xlabel(v_x, fontsize=9)
            ax.set_ylabel(v_y, fontsize=9)
            ax.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()

    if sw_exp:
        if ruta and not os.path.exists(ruta):
            os.makedirs(ruta, exist_ok=True)
            
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Gráfico guardado en: {ruta_guardado}")
    else:
        plt.show()
        
    plt.close()

def graf_comparativa_models_reg(resultado_modelos, nombre_archivo, ruta, sw_exp=True):
    if not os.path.exists(ruta):
        os.makedirs(ruta)
    
    if not resultado_modelos:
        print("Error: El diccionario de modelos está vacío.")
        return
        
    primer_modelo = list(resultado_modelos.values())[0]
    if not hasattr(primer_modelo, 'metricas') or not hasattr(primer_modelo.metricas, 'r2'):
        print("Error: Los modelos proveídos no contienen las métricas de regresión requeridas.")
        return

    nombres = list(resultado_modelos.keys())
    r2_scores, maes, rmses = [], [], []
    for mod in resultado_modelos.values():
        r2_scores.append(mod.metricas.r2)
        maes.append(mod.metricas.mae)
        rmses.append(mod.metricas.rmse)
    
    diseno_matriz = [
        ['R', 'R'],
        ['M', 'S']
    ]
    
    fig, ax_dict = plt.subplot_mosaic(diseno_matriz, figsize=(12, 10))
    fig.suptitle('Comparación Global de Rendimiento de Modelos de Regresión', fontsize=15, fontweight='bold', y=0.98)
    
    metricas_data = [
        (ax_dict['R'], 'Coeficiente de Determinación (R²)', r2_scores, 'Mayor es mejor'),
        (ax_dict['M'], 'Error Absoluto Medio (MAE)', maes, 'Menor es mejor'),
        (ax_dict['S'], 'Raíz del Error Cuadrático Medio (RMSE)', rmses, 'Menor es mejor')
    ]
    colores = ['#4C72B0', '#55A868', '#C44E52', '#8172B2', '#CCB974', '#64B5CD'][:len(nombres)]
    
    for ax, titulo, valores, subtitulo in metricas_data:
        barras = ax.bar(nombres, valores, color=colores, edgecolor='black', alpha=0.85)
        
        ax.set_title(f"{titulo} ({subtitulo})", fontsize=11, fontweight='semibold')
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        
        max_val = max(valores) if max(valores) > 0 else 0
        min_val = min(valores) if min(valores) < 0 else 0
        ax.set_ylim(min_val * 1.1, max_val * 1.2 if max_val != 0 else 1.0)

        ax.set_xticks(range(len(nombres)))
        ax.set_xticklabels(nombres, rotation=45, ha='right')
        
        ymin, ymax = ax.get_ylim()
        rango_y = ymax - ymin
        
        for barra in barras:
            yval = barra.get_height()
            va_dir = 'bottom' if yval >= 0 else 'top'
            
            offset = rango_y * 0.015 if yval >= 0 else -rango_y * 0.025
            
            ax.text(
                barra.get_x() + barra.get_width()/2, 
                yval + offset, 
                f'{yval:.4f}', 
                ha='center', 
                va=va_dir, 
                fontsize=9, 
                fontweight='bold'
            )

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    
    if sw_exp:
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Gráfico guardado en: {ruta_guardado}")
    else:
        plt.show()
        
    plt.close()

def graf_dispersion_real_test(X_test, y_test, resultado_modelos, nombre_archivo, ruta, sw_exp=True):
    if not os.path.exists(ruta):
        os.makedirs(ruta)
    
    if not resultado_modelos:
        print("Error: El diccionario de modelos está vacío.")
        return

    nombres_modelos = list(resultado_modelos.keys())
    num_modelos = len(nombres_modelos)
    
    y_test_min = y_test.min()
    y_test_max = y_test.max()
    
    if num_modelos == 1:
        fig, axes = plt.subplots(1, 1, figsize=(6, 6), squeeze=False)
    else:
        cols = min(num_modelos, 3)
        filas = int(np.ceil(num_modelos / cols))
        fig, axes = plt.subplots(filas, cols, figsize=(5 * cols, 5 * filas), squeeze=False)
    
    axes = axes.flatten()
    colores = ['#4C72B0', '#55A868', '#C44E52', '#8172B2', '#CCB974', '#64B5CD']

    for i, nombre in enumerate(nombres_modelos):
        ax = axes[i]
        modelo = resultado_modelos[nombre]
        
        predicciones = modelo.predict(X_test)
        
        ax.scatter(y_test, predicciones, alpha=0.4, color=colores[i % len(colores)], edgecolors='none', label='Predicciones')
        
        lims = [
            min(y_test_min, predicciones.min()),
            max(y_test_max, predicciones.max())
        ]
        ax.plot(lims, lims, color='red', linestyle='--', linewidth=2, alpha=0.8, label='Ideal (45°)')
        
        r2_val = modelo.metricas.r2 if hasattr(modelo, 'metricas') else 0
        
        ax.set_title(f"{nombre}\n(R²: {r2_val:.4f})", fontsize=11, fontweight='semibold')
        ax.set_xlabel('Valores Reales', fontsize=9)
        ax.set_ylabel('Valores Predichos', fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(fontsize=8, loc='upper left')
        ax.set_aspect('equal', adjustable='box')

    for j in range(num_modelos, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle('Análisis de Dispersión: Valores Reales vs. Predichos', fontsize=14, fontweight='bold', y=0.98)
    
    plt.tight_layout()

    if sw_exp:
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Gráfico guardado en: {ruta_guardado}")
    else:
        plt.show()
        
    plt.close()

def graf_comparativa_clustering(resultado_modelos, nombre_archivo, ruta, sw_exp=True):
    if not os.path.exists(ruta):
        os.makedirs(ruta)
    
    if not resultado_modelos:
        print("Error: El diccionario de modelos está vacío.")
        return
        
    primer_modelo = next(iter(resultado_modelos.values()))
    if not hasattr(primer_modelo, 'metricas') or not hasattr(primer_modelo.metricas, 'silhouette'):
        print("Error: Los modelos proveídos no contienen las métricas de clustering requeridas.")
        return

    nombres = list(resultado_modelos.keys())
    silhouettes = [mod.metricas.silhouette for mod in resultado_modelos.values()]
    db_scores = [mod.metricas.davies_bouldin for mod in resultado_modelos.values()]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle('Comparación de Calidad Geométrica de Clústeres', fontsize=14, fontweight='bold', y=0.98)
    colores = ['#4C72B0', '#55A868', '#C44E52', '#8172B2', '#CCB974', '#64B5CD']
    
    config_paneles = [
        (axes[0], 'Coeficiente de Silueta', silhouettes, 'Mayor es mejor (Rango: -1 a 1)'),
        (axes[1], 'Índice Davies-Bouldin', db_scores, 'Menor es mejor (Rango: 0 a ∞)')
    ]

    for ax, titulo, valores, subtitulo in config_paneles:
        valores_limpios = [0 if np.isnan(v) else v for v in valores]
        
        barras = ax.bar(nombres, valores_limpios, color=colores[:len(nombres)], edgecolor='black', alpha=0.8)
        
        ax.set_title(f"{titulo}\n({subtitulo})", fontsize=11, fontweight='semibold')
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        ax.set_xticks(range(len(nombres)))
        ax.set_xticklabels(nombres, rotation=15, ha='right', fontsize=9)
        
        ax.margins(y=0.18) 

        for idx, barra in enumerate(barras):
            h = barra.get_height()
            
            if np.isnan(valores[idx]):
                ax.text(barra.get_x() + barra.get_width()/2, 0.02, 'N/A', 
                        ha='center', va='bottom', fontsize=9, color='red', fontweight='bold')
                continue
                
            va_dir = 'bottom' if h >= 0 else 'top'
            offset = h * 0.02 if h >= 0 else h * 0.05
            
            ax.text(
                barra.get_x() + barra.get_width()/2, 
                h + offset, 
                f'{h:.4f}', 
                ha='center', 
                va=va_dir, 
                fontsize=9, 
                fontweight='bold'
            )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    
    if sw_exp:
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Gráfico guardado en: {ruta_guardado}")
    else:
        plt.show()
        
    plt.close()

def graf_metodo_codo(valores_k, inercias, k_optimo, nombre_archivo, ruta, sw_exp=True):
    if not os.path.exists(ruta):
        os.makedirs(ruta)        
    
    if valores_k is None or inercias is None or k_optimo is None:
        print("Error: No se pueden graficar datos nulos o inválidos.")
        return

    plt.figure(figsize=(7, 5))
    
    plt.plot(valores_k, inercias, marker='o', markersize=6.5, color='#4C72B0', 
             linestyle='-', linewidth=2, markeredgecolor='black', alpha=0.9, label='Inercia')
    
    plt.axvline(x=k_optimo, color='#C44E52', linestyle='--', linewidth=2, 
                label=f'K Óptimo Calculado ({k_optimo})')

    plt.title('Optimización de Clústeres: Método del Codo', fontsize=12, fontweight='bold', pad=15)
    plt.xlabel('Número de Clústeres (K)', fontsize=10)
    plt.ylabel('Inercia (Suma de Cuadrados Internos)', fontsize=10)
    
    plt.xticks(valores_k, fontsize=9)
    plt.yticks(fontsize=9)
    
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(fontsize=9, loc='upper right')
    
    plt.tight_layout()

    if sw_exp:
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Gráfico guardado en: {ruta_guardado}")
    else:
        plt.show()
        
    plt.close()
    
def graf_curva_kdist(distancias_k, eps_optimo, nombre_archivo, ruta, sw_exp=True):
    if not os.path.exists(ruta):
        os.makedirs(ruta)        
    
    if distancias_k is None or eps_optimo is None:
        print("Error: No se pueden graficar datos nulos o inválidos.")
        return

    plt.figure(figsize=(7, 5))
    
    plt.plot(distancias_k, color='#C44E52', linewidth=2.5, alpha=0.9, label='Distancia K-dist')
    
    plt.axhline(y=eps_optimo, color='#4C72B0', linestyle='--', linewidth=2, 
                label=f'Eps Óptimo Calculado ({eps_optimo:.4f})')

    plt.title('Curva K-dist: Diagnóstico de Eps para DBSCAN', fontsize=12, fontweight='bold', pad=15)
    plt.xlabel('Puntos ordenados por distancia de vecindad', fontsize=10)
    plt.ylabel('Distancia al k-ésimo vecino', fontsize=10)
    
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(fontsize=9, loc='upper left')
    
    plt.tight_layout()

    if sw_exp:
        ruta_guardado = os.path.join(ruta, f"{nombre_archivo}.png")
        plt.savefig(ruta_guardado, dpi=300, bbox_inches='tight')
        print(f"Gráfico K-dist guardado exitosamente en: {ruta_guardado}")
    else:
        plt.show()
        
    plt.close()

def calcula_met_codo(X, modelo):
    clase_modelo = type(modelo).__name__
    if "KMeans" not in clase_modelo:
        print(f"Error: Esta función solo es aplicable a modelos KMeans. Recibido: {clase_modelo}")
        return None, None, None

    valores_k = list(range(2, 16))
    inercias = []
    
    random_st = modelo.random_state if hasattr(modelo, 'random_state') else 42
    n_init_val = modelo.n_init if hasattr(modelo, 'n_init') else 'auto'

    for k in valores_k:
        km_prueba = KMeans(n_clusters=k, random_state=random_st, n_init=n_init_val)
        km_prueba.fit(X)
        inercias.append(km_prueba.inertia_)
    
    arr_inercias = np.array(inercias)
    arr_k = np.array(valores_k)

    p1 = np.array([arr_k[0], arr_inercias[0]])
    p2 = np.array([arr_k[-1], arr_inercias[-1]])
    
    p_actuales = np.column_stack((arr_k, arr_inercias))
    
    numeradores = np.abs(np.cross(p2 - p1, p1 - p_actuales))
    denominador = np.linalg.norm(p2 - p1)
    distancias = numeradores / denominador
    
    k_optimo = arr_k[np.argmax(distancias)]
    
    print(f"Punto óptimo en K = {k_optimo}\n")
    return valores_k, inercias, int(k_optimo)

def calcula_curva_kdist(X, modelo):
    clase_modelo = type(modelo).__name__
    if "DBSCAN" not in clase_modelo:
        print(f"Error: Esta función solo es aplicable a modelos DBSCAN. Recibido: {clase_modelo}")
        return None, None

    k_vecinos = modelo.min_samples if hasattr(modelo, 'min_samples') else 5
    
    nbrs = NearestNeighbors(n_neighbors=k_vecinos)
    nbrs.fit(X)
    distancias, _ = nbrs.kneighbors(X)
    
    distancias_k = np.sort(distancias[:, k_vecinos - 1])
    indices = np.arange(len(distancias_k))
    
    p1 = np.array([indices[0], distancias_k[0]])
    p2 = np.array([indices[-1], distancias_k[-1]])
    
    p_actuales = np.column_stack((indices, distancias_k))
    
    numeradores = np.abs(np.cross(p2 - p1, p1 - p_actuales))
    denominador = np.linalg.norm(p2 - p1)
    distancias_ortogonales = numeradores / denominador
    
    idx_optimo = np.argmax(distancias_ortogonales)
    eps_optimo = distancias_k[idx_optimo]
    
    print(f"Valor óptimo 'eps' = {eps_optimo:.4f}\n")
    return distancias_k, float(eps_optimo)

@dataclass(slots=True)
class MetricasRegresion:
    nombre: str
    r2: float
    mae: float
    rmse: float
        
    def __repr__(self):
        return f"Metricas {self.nombre}: (R²={self.r2:.4f}, MAE={self.mae:.4f}, RMSE={self.rmse:.4f})"

@dataclass(slots=True)
class MetricasClasificacion:
    nombre: str
    accuracy: float
    precision: float
    recall: float
    f1: float
        
    def __repr__(self):
        return f"Metricas {self.nombre}: (Accuracy={self.accuracy:.4f}, Precision={self.precision:.4f}, Recall={self.recall:.4f}, F1-Score={self.f1:.4f})"

@dataclass(slots=True)
class MetricasClustering:
    nombre: str
    n_clusters: int
    silhouette: float
    davies_bouldin: float
        
    def __repr__(self):
        return f"Metricas {self.nombre}: (Clusters={self.n_clusters}, Silhouette={self.silhouette:.4f}, Davies-Bouldin={self.davies_bouldin:.4f})"

class ResumenGlobal:
    def __init__(self, lista_metricas):
        self.lista_metricas = lista_metricas
        
    def __repr__(self):
        return "\n".join(str(m) for m in self.lista_metricas)
    
class DiccionarioModelos(dict):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.update(*args, **kwargs)

    def __setitem__(self, key, value):
        super().__setitem__(key.lower() if isinstance(key, str) else key, value)

    def __getitem__(self, key):
        return super().__getitem__(key.lower() if isinstance(key, str) else key)

    def __contains__(self, key):
        return super().__contains__(key.lower() if isinstance(key, str) else key)

    def update(self, *args, **kwargs):
        for k, v in dict(*args, **kwargs).items():
            self[k] = v

    @property
    def metricas(self):
        return ResumenGlobal([mod.metricas for mod in self.values() if hasattr(mod, 'metricas')])

ALGORITMOS_SUPERVISADOS_BASE = {
    False: {
        "linear_regression": LinearRegression(),
        "svm": SVR(kernel='rbf'),
        "svr": SVR(kernel='rbf'),
        "knn": KNeighborsRegressor(n_neighbors=5),
        "random_forest_regressor": RandomForestRegressor(random_state=42),
        "random_forest": RandomForestRegressor(random_state=42)
    },
    True: {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "naive_bayes": GaussianNB(),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "svm": SVC(kernel='rbf', random_state=42),
        "svc": SVC(kernel='rbf', random_state=42),
        "random_forest_classifier": RandomForestClassifier(random_state=42),
        "random_forest": RandomForestClassifier(random_state=42)
    }
}

ALGORITMOS_CLUSTERING_BASE = {
    "kmeans": KMeans(n_clusters=3, random_state=42, n_init='auto'),
    "k-means": KMeans(n_clusters=3, random_state=42, n_init='auto'),
    "gmm": GaussianMixture(n_components=3, random_state=42),
    "gaussian_mixture": GaussianMixture(n_components=3, random_state=42),
    "dbscan": DBSCAN(eps=0.5, min_samples=5)
}

def modelos_supervisados(X_train, X_test, y_train, y_test, nom_modelos, es_clasificacion=False):
    if isinstance(nom_modelos, str):
        nom_modelos = [nom_modelos]
    
    nom_modelos = [(m, m.lower()) for m in nom_modelos]
    modelos_entrenados = DiccionarioModelos()
    
    modelos_disponibles = ALGORITMOS_SUPERVISADOS_BASE[es_clasificacion]
    modelos_opuestos = ALGORITMOS_SUPERVISADOS_BASE[not es_clasificacion]
    
    for nombre_original, nombre_min in nom_modelos:
        if nombre_min not in modelos_disponibles:
            if nombre_min in modelos_opuestos:
                print(f"Advertencia: '{nombre_original}' existe, pero requieres activar es_clasificacion={not es_clasificacion} para usarlo.")
            else:
                print(f"Error: El modelo '{nombre_original}' no está registrado en el sistema.")
            continue
            
        modelo = clone(modelos_disponibles[nombre_min])
        
        modelo.fit(X_train, y_train)
        predicciones = modelo.predict(X_test)
        
        if not es_clasificacion:
            r2 = r2_score(y_test, predicciones)
            mae = mean_absolute_error(y_test, predicciones)
            rmse = np.sqrt(mean_squared_error(y_test, predicciones))
            modelo.metricas = MetricasRegresion(nombre_original, r2, mae, rmse)
        else:
            acc = accuracy_score(y_test, predicciones)
            prec = precision_score(y_test, predicciones, average='macro', zero_division=0)
            rec = recall_score(y_test, predicciones, average='macro', zero_division=0)
            f1 = f1_score(y_test, predicciones, average='macro', zero_division=0)
            modelo.metricas = MetricasClasificacion(nombre_original, acc, prec, rec, f1)
            
        modelos_entrenados[nombre_original] = modelo
    
    return modelos_entrenados

def modelos_clustering(X, nom_modelos, k_opt=None, eps_opt=None):
    if isinstance(nom_modelos, str):
        nom_modelos = [nom_modelos]
    
    nom_modelos = [(m, m.lower()) for m in nom_modelos]
    modelos_entrenados = DiccionarioModelos()
    
    for nombre_original, nombre_min in nom_modelos:
        if nombre_min not in ALGORITMOS_CLUSTERING_BASE:
            print(f"Error: El algoritmo '{nombre_original}' no está registrado para Clustering.")
            continue
            
        modelo = clone(ALGORITMOS_CLUSTERING_BASE[nombre_min])
        
        if k_opt is not None:
            if hasattr(modelo, 'n_clusters'):
                modelo.n_clusters = k_opt
            elif hasattr(modelo, 'n_components'):
                modelo.n_components = k_opt
        
        if eps_opt is not None and hasattr(modelo, 'eps'):
            modelo.eps = eps_opt
        
        modelo.fit(X)
        
        if nombre_min in ["gmm", "gaussian_mixture"]:
            etiquetas = modelo.predict(X)
        else:
            etiquetas = modelo.labels_
            
        n_clusters_reales = len(set(etiquetas)) - (1 if -1 in etiquetas else 0)
        
        if n_clusters_reales > 1:
            sil = silhouette_score(X, etiquetas)
            db_score = davies_bouldin_score(X, etiquetas)
        else:
            sil, db_score = float('nan'), float('nan')
            print(f"Advertencia: '{nombre_original}' generó menos de 2 clusters válidos. No se calcularon métricas.")
         
        modelo.metricas = MetricasClustering(nombre_original, n_clusters_reales, sil, db_score)
        modelo.labels_predichas_ = etiquetas
        
        modelos_entrenados[nombre_original] = modelo
        
    print("")
    return modelos_entrenados
