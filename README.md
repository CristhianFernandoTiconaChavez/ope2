# Inventarios y Optimización de Redes — Proyecto

Resumen
-------
Implementación de los conceptos del PDF de la asignatura: EOQ/EPQ, safety stock y ROP; clasificación ABC con niveles de servicio; simulación Monte Carlo para comparar políticas; y un prototipo MILP para optimización de la red (apertura y asignación de centros).

Requisitos
----------
- Python 3.10+ recomendado
- Instala dependencias:

```bash
pip install -r requirements.txt
```

Uso rápido
----------
1. Genera el CSV de inventario (el pipeline obtiene datos desde una URL por defecto):

```bash
python pipeline_preprocs.py
```

2. Inicia el dashboard (Streamlit):

```bash
streamlit run dashboard_app.py
```

Estructura y archivos clave
---------------------------
- `pipeline_preprocs.py`: prepara `data/inventario_por_subcategoria.csv` (EOQ/EPQ, ABC, ROP, safety stock).
- `models_inventory.py`: implementa `eoq()`, `epq()`, `safety_stock()`, `rop()` y utilidades (ABC, service level mapping).
- `simulator.py`: lógica de simulación Monte Carlo y funciones para comparar políticas.
- `dashboard_app.py`: interfaz Streamlit reorganizada en pestañas: `Resumen`, `Simulación`, `Optimización`, `Avanzado`.
- `opt_network.py`: prototipo MILP para decidir apertura de CDs y asignación de demanda regional.

Notas importantes y limitaciones
--------------------------------
- Datos: el pipeline usa una fuente pública y genera demanda sintética para el prototipo. Para resultados fieles al PDF debes proporcionar o parametrizar los valores reales (S, H, lead times, costos de apertura/transporte, capacidades).
- MILP: es un modelo básico de facility-location; no incluye todos los detalles multi-echelon o restricciones operativas avanzadas que un despliegue real exigiría.
- Sensibilidad: la pestaña `Avanzado` permite explorar multiplicadores de `H` y niveles de servicio; es recomendable ejecutarla antes de tomar decisiones operativas.

Limpieza y mantenimiento
------------------------
- He eliminado archivos de prueba y copias innecesarias del repo. Si quieres borrar los `__pycache__` y `.pyc` locales, ejecuta en PowerShell desde la carpeta del proyecto:

```powershell
Get-ChildItem -Path . -Recurse -Force -Include '__pycache__' | Remove-Item -Recurse -Force
Get-ChildItem -Path . -Recurse -Force -Filter '*.pyc' | Remove-Item -Force
```

Cómo contribuir o calibrar para el PDF
-------------------------------------
- Si nos das los parámetros numéricos del PDF (costos `S`, tasas `H`, lead times, capacidades y costos de transporte), los incorporaré en el pipeline y en `opt_network.py` para reproducir los ejemplos numéricos exactamente.

Contacto / Siguientes pasos
---------------------------
- Puedo:
	- añadir validación numérica contra ejemplos del PDF,
	- parametrizar la UI para aceptar los valores del PDF directamente,
	- generar slides/resumen ejecutivo para la exposición.

Indica qué prefieres que haga a continuación.
