# AUDITORÍA DE LÍNEA BASE: INFRAESTRUCTURA DE TESTING, MÉTRICAS Y EVALUACIÓN (KINETOPUS ENGINE v2.0.0 → v2.1)

> **Estado del Documento:** Línea Base Oficial de Auditoría Cuantitativa (`@AUDITOR` / `@ARCHITECT`)  
> **Política de Congelamiento:** `paper/` permanece 100% congelado como registro histórico del preprint `v2.0.0`; `src/` y `app.py` no han sido alterados durante esta fase diagnóstica.  
> **Script Permanente de Verificación:** [`scripts/audit_evaluation_system.py`](../scripts/audit_evaluation_system.py) (`seed = 42`, `numpy.float64` contiguo, 0 llamadas de red).  
> **Telemetría de Hardware Verificada (Ejecución End-to-End):** Python `3.14.3` | Runtime total: **`484.43 s`** | Peak Python Heap (`tracemalloc`): **`95.82 MiB`** | Peak Process RSS: **`640.46 MiB`** (**`3.91%`** del tope inquebrantable de `16 GiB RAM`).

---

## 0. Resumen Ejecutivo y Matriz de Severidad

Antes de iterar el motor físico o los hiperparámetros hacia **KineTopus v2.1**, esta auditoría somete a escrutinio empírico la validez de **cómo medimos el éxito**: la suite de tests automatizados (`tests/`), la métrica de acoplamiento in-sample (`SINDy R²`), las métricas predictivas out-of-sample (`CumHit`, `MAPE`, `RMSE`, `Profit`, `TDA`, `MCC`), la calibración probabilística del cono Monte Carlo / Ljung-Box y el protocolo Walk-Forward (`notebooks_val/unified_benchmark_db.csv` y `optimization_lab/`).

La conclusión central es contundente: **el sistema actual de evaluación presenta distorsiones estructurales severas tanto in-sample como out-of-sample que impiden optimizar de forma confiable el acoplamiento función-precio o certificar ventaja direccional neta (Alpha) frente a la tasa base del mercado.**

| ID | Pilar Auditado | Severidad | Hallazgo Empírico Verificado | Estado Actual |
| :--- | :--- | :---: | :--- | :---: |
| **F-01** | Higiene Git & Ablación | **CRÍTICA** | **`98` entradas previas rastreadas sucias** en `git status` (`95` borrados `D`, `3` modificados `M`) más los `2` artefactos nuevos de esta auditoría; `src/quant_engine/physics_backup_v1.py` tiene `0` commits en toda la historia Git (`ModuleNotFoundError` en `OriginalWalkForwardEvaluator`). | 🔴 Roto |
| **F-02** | Suite `pytest` & Contratos CBE | **ALTA** | `pytest tests/` arroja **`27 passed, 8 failed, 1,053 warnings` (`72.33s`)**: divergencia de esquema `247` vs `367` vs `364` columnas, `list` vs `np.int32` en `nervous.py`, `UnboundLocalError` (`best_drift`) en `evaluator.py:108`, y `5` módulos `src/` sin tests directos (incluyendo bugs verificados en `symbolic.py:187` y `quant_widgets.py:81,247,291`). | 🔴 Roto |
| **F-03** | Cuellos de Botella en Tests/Eval | **ALTA** | `SpectralAnalyzer.analyze()` en Windows usa `ProcessPoolExecutor` para 2 columnas: **`17,753.25 ms`** vs **`1.1586 ms`** en proceso (**`15,323.0x` más lento**). Rollout MC llama 300 veces a `pysindy.predict()` (**`3,798.60 ms`** vs **`110.94 ms`** en NumPy puro = **`34.2x`**). Latencia en DB grabada como **`0.0000 ms`** (`100%` de filas KineTopus/ARIMA). | 🟠 Degradado |
| **F-04** | Acoplamiento In-Sample (`SINDy R²`) | **CRÍTICA** | **6 mecanismos** desconectan `SINDy R²` del precio real: (1) evaluación en derivadas ($\rho = +0.2061, p=0.0703$ vs precio in-sample; $\rho = -0.2221$ vs OOS B1), (2) promedio 50/50 con $\dot{V}$, (3) colapso a **0 nudos interiores** en **`100%`** de caminatas aleatorias (`s/TSS = 47.3x`, hasta `R² = 0.4729` en ruido puro), (4) deriva del spline global en UI (`quant_widgets.py:84`: mediana $R^2_P = \mathbf{-372.81}$ y **salto discontinuo mediano de `1,845.31%` en $t=T$**, sin graficar jamás la curva in-sample de SINDy), (5) amortiguamiento `* 0.99` ausente en `.fit()` que hunde juguetes perfectos de `R² = +0.9999` a **`-4.03` / `-12.90` / `-3,251.29`**, y (6) grid de `threshold` sin BIC (`<= 0.001` en **`94.87%`** de ventanas). | 🔴 Inválido para Optimización |
| **F-05** | Sesgo Alcista en `CumHit` / `Profit` | **CRÍTICA** | Reconstrucción exacta (`100.0%` precisión en B1/B10/B30/B60) sobre `unified_benchmark_db.csv` demuestra que el baseline trivial **Always-Long (`+1`)** logra **`57.48%` (B1), `63.64%` (B10), `68.53%` (B30) y `74.41%` (B60)** (`Profit B60 = +53.91%`), superando a KineTopus en **todos los horizontes** (`-3.26 pp` a `-18.72 pp` pareado) y en **5 de 6 activos** en B30 (`True MCC` de KineTopus en B60 = **`+0.0063`**, inferior a `ARIMA` en los 4 horizontes: `+0.0713` a `+0.1469`). | 🔴 Sesgado |
| **F-06** | Cono Monte Carlo & Ljung-Box | **CRÍTICA** | **0 llamadas** a `acorr_ljungbox` en `src/` o `tests/` (solo **`21.79%`** de residuos spline y **`28.21%`** de residuos totales SINDy pasan $p > 0.05$). El cono estocástico `[P5, P95]` (nominal `90%`) tiene cobertura empírica real de **`16.22%` (B1), `8.11%` (B10), `0.00%` (B30) y `0.00%` (B60)**. | 🔴 No Calibrado |
| **F-07** | Solapamiento Walk-Forward & CSVs | **ALTA** | Solapamiento de **`86.67%` (B30)** y **`93.33%` (B60)** reduce `N = 705` a **`N_eff = 244.1` (B30)** y **`174.9` (B60)** (`z_HAC = +1.599, p = 0.0549` no significativo en B60; Diebold-Mariano HAC vs Always-Long = **`-2.55`** en B30 y **`-4.35`** en B60). `(XLF, ARIMA)` reciclado con `54` filas, `100% NaN` en `B16..B60`/`RMSE`/`Profit` y `Naive_MAPE` incompatible (`1.0739%` vs `1.7492%`). | 🔴 Contaminado |
| **F-08** | `optimization_lab` & Data Leakage | **CRÍTICA** | `real_market_pipeline.py` entrenó `real_fitness_equation_weights.csv` sobre el **mismo corte OOS `tail(2000).iloc[1850:]` de los mismos 50 activos** validados en `validation_suite.py`. `tuner_utils.py` omite `StandardScaler` y `regimes_sq` (acuerdo de `drift_k` óptimo = **`40.0%`**). En 100 universos sintéticos sin sesgo alcista, todos los auto-tuners promedian **`49.09% – 49.16%`** (`< 50%`). | 🔴 Fuga OOS & Bug Escala |

```mermaid
flowchart TD
    subgraph InSample ["1. Patología In-Sample (Acoplamiento Función-Precio)"]
        S1["Log-Returns sin Z-Score\nVar(r) ~ 4e-4 vs s asumiendo Var=1"] --> S2["Colapso Spline (0 nudos interiores\nen 97.4% ventanas reales / 100% RW)"]
        S2 --> S3["SINDy ajusta derivadas suaves\n50% dr/dt + 50% dV/dt sin BIC"]
        S3 --> S4["Rollout inyecta *0.99 y clip [-3,3]\nno presentes durante .fit()"]
        S4 --> S5["R² SINDy alto (0.46 - 1.00)\ncon Trayectoria Precio R² < 0"]
    end

    subgraph OutOfSample ["2. Patología Out-of-Sample (Validación & Backtesting)"]
        O1["Universo 2016-2026 Alcista\nBase Rate Long: 68.5% (B30) / 74.4% (B60)"] --> O2["CumHit contra H0=50% y\nTDA = HR - 0.50 (falsa mitigación)"]
        O3["Stride=20 vs Horizonte=300\n93.3% Solapamiento (VIF 4.03x)"] --> O4["Inflación de significancia z_iid\ny reciclaje parcial ARIMA/XLF"]
        O5["Cono MC [P5, P95] ignorado en CBE\nCobertura real: 0.0% en B30/B60"] --> O6["Riesgo probabilístico y\ndrawdowns intermedios invisibles"]
    end

    InSample --> Verdict["Diagnóstico Base v2.0.0:\nImposible optimizar acoplamiento o Alpha\nsin reformar primero las métricas hacia v2.1"]
    OutOfSample --> Verdict
```

---

## 1. Higiene del Repositorio, Infraestructura de Testing y Contratos CBE

### 1.1 Estado del Árbol de Trabajo Git y Archivo Fantasma de Ablación
La inspección forense ejecutada por `audit_environment_and_git()` sobre el entorno actual (`Python 3.14.3`, `numpy 2.4.2`, `scipy 1.17.0`, `pysindy 2.1.0`, `torch 2.13.0+cpu`, `scikit-learn 1.8.0`, `statsmodels 0.14.6`) detecta:

1. **Árbol de trabajo no sellado (`98` entradas previas rastreadas sucias en `git status --porcelain`, más `2` archivos nuevos de esta auditoría):**
   - **`95` archivos borrados sin stagear (`D`)**, incluyendo [`TEST_INFRA.md`](../TEST_INFRA.md) *(en `HEAD`)*, `PROJECT.md`, `src/quant_engine/evaluator_original.py`, `src/core/config.py` y la totalidad del árbol `optimization_lab/` (código y matrices CSV/JSON de Fase 12).
   - **`3` archivos modificados sin stagear (`M`):** [`app.py`](../app.py), [`notebooks_val/run_benchmark.py`](../notebooks_val/run_benchmark.py) y [`requirements.txt`](../requirements.txt).
2. **Irreproducibilidad desde código de `Kinetopus_Original`:**
   - En `HEAD`, `src/quant_engine/evaluator_original.py` ejecuta `from src.quant_engine.physics_backup_v1 import PhysicsDiscoverer`.
   - `git log --all --full-history -- "*physics_backup_v1*"` devuelve **`0` commits**: el archivo `physics_backup_v1.py` jamás fue versionado en Git ni existe en disco, provocando `ModuleNotFoundError` inmediato. Las `715` filas de `Kinetopus_Original` en [`notebooks_val/unified_benchmark_db.csv`](../notebooks_val/unified_benchmark_db.csv) no pueden regenerarse desde el repositorio actual.

### 1.2 Radiografía de Ejecución Real de `pytest tests/`
La ejecución íntegra de `python -m pytest tests/ --tb=short -q` arroja **`27 passed, 8 failed, 1,053 warnings` en `72.33s`**:

| Archivo de Test | Test Fallido | Error Exacto | Causa Raíz Técnica |
| :--- | :--- | :--- | :--- |
| [`tests/test_cbe_e2e.py`](../tests/test_cbe_e2e.py) | `test_tier1_evaluator_parameter_flexibility` | `AssertionError: assert 127 == 87` | Se añadieron `RMSE_B{b}` y `Profit_B{b}` (`6` métricas/bloque en vez de `4`: $7 + 20\times 6 = 127$), sin actualizar tests ni `TEST_INFRA.md`. |
| [`tests/test_cbe_e2e.py`](../tests/test_cbe_e2e.py) | `test_tier3_metric_schema_247_columns` | `AssertionError: assert 367 == 247` | Contrato real de `Naive`/`LSTM` a 60 bloques es $7 + 60\times 6 = 367$ columnas (incluso el comentario en `naive_evaluator.py:51` sigue diciendo `247`). |
| [`tests/test_lstm_evaluator.py`](../tests/test_lstm_evaluator.py) | `test_lstm_schema_exact_247_columns` | `AssertionError: assert 367 == 247` | Misma deriva de esquema (`247` $\to$ `367` columnas). |
| [`tests/test_lstm_evaluator.py`](../tests/test_lstm_evaluator.py) | `test_lstm_custom_horizon_blocks_schema` | `AssertionError: assert 127 == 87` | Misma deriva de esquema para 20 bloques (`87` $\to$ `127` columnas). |
| [`tests/test_naive_evaluator.py`](../tests/test_naive_evaluator.py) | `test_naive_evaluator_basic` | `AssertionError: 367 != 247` | Misma deriva de esquema (`247` $\to$ `367` columnas). |
| [`tests/test_naive_evaluator.py`](../tests/test_naive_evaluator.py) | `test_naive_evaluator_empty_or_short_df` | `AssertionError: 367 != 247` | Misma deriva de esquema en DataFrame vacío de serie corta. |
| [`tests/test_nervous.py`](../tests/test_nervous.py) | `test_cusum_regime_shift` | `AttributeError: 'list' object has no attribute 'dtype'` | [`src/quant_engine/nervous.py`](../src/quant_engine/nervous.py) (línea 143) convirtió `macro_shifts.tolist()` a `list` de Python para `app.py`, rompiendo el contrato `np.int32` exigido en `test_nervous.py:59`. |
| [`tests/test_physics.py`](../tests/test_physics.py) | `test_sindy_stochastic_monte_carlo` | `AssertionError: 960.80ms < 500.0ms` | [`src/quant_engine/physics.py`](../src/quant_engine/physics.py) ejecuta dos bucles Python de 150 pasos invocando `self.model.predict()` 300 veces con overhead de validación `scikit-learn`. |

Adicionalmente, **1,052 de los 1,053 warnings** provienen de `UserWarning: Sparsity parameter is too big (...) and eliminated all coefficients` dentro del grid search indiscriminado de `PhysicsDiscoverer.extract_equations()`, y el warning restante es `RuntimeWarning: invalid value encountered in divide` en [`src/quant_engine/naive_evaluator.py`](../src/quant_engine/naive_evaluator.py) (línea 90) al ingresar `±np.inf` sin sanitizar.

### 1.3 Inconsistencia de Contratos entre los 4 Evaluadores CBE
La auditoría dinámica en `audit_pillar1_testing_and_contracts()` demuestra que **ninguno de los 4 evaluadores cumple simultáneamente el mismo contrato estructural**:

| Propiedad Contractual | `WalkForwardEvaluator` (`Kinetopus`) | `AutoARIMAWalkForwardEvaluator` (`ARIMA`) | `NaiveWalkForwardEvaluator` (`Naive`) | `LSTMWalkForwardEvaluator` (`LSTM`) |
| :--- | :---: | :---: | :---: | :---: |
| Acepta `context_window` en `__init__` | ✅ Sí | ❌ **No** | ✅ Sí | ✅ Sí |
| Defaults de `.run(horizon, blocks)` | `(150, 15)` $\to$ `94` cols | `(150, 15)` $\to$ `94` cols | `(300, 60)` $\to$ `367` cols | `(300, 60)` $\to$ `367` cols |
| Columnas reales en `(horizon=300, blocks=60)` | **`364`** | **`364`** | **`367`** | **`367`** |
| Metadatos omitidos | `Model`, `Ticker`, `Latencia_ms` | `Model`, `Ticker`, `Latencia_ms` | Ninguno | Ninguno |
| Shape en serie corta (`len < W_init + H`) | **`(0, 0)`** (pierde esquema) | **`(0, 0)`** (pierde esquema) | **`(0, 367)`** | **`(0, 367)`** |
| Comportamiento si `horizon % blocks != 0` (`30 % 7`) | ⚠️ **Truncamiento silencioso** (descarta 2/30 velas finales) | ⚠️ **Truncamiento silencioso** (descarta 2/30 velas finales) | ✅ `ValueError` explícito | ✅ `ValueError` explícito |
| Comportamiento si `tuner.run_search()` falla dentro de `try:` | ❌ **`UnboundLocalError` (`best_drift` en `evaluator.py:108`)** | N/A | N/A | N/A |
| Latencia real medida por 1 paso (`500` velas, `H=300`) | **`57,356.23 ms`** | **`835.22 ms`** | **`41.13 ms`** | **`8,800.84 ms`** |
| Latencia reportada en `unified_benchmark_db.csv` | **`0.0000 ms` (100% filas)** | **`0.0000 ms` (100% filas)** | `0.0437 ms` (mediana) | `1,524.72 ms` (mediana) |

> **Hallazgo Crítico sobre Latencia:** En [`notebooks_val/run_benchmark.py`](../notebooks_val/run_benchmark.py) (líneas 88–89), al no existir la columna `Latencia_ms` en la salida de `WalkForwardEvaluator` ni `AutoARIMAWalkForwardEvaluator`, el script rellena `df_save['Latencia_ms'] = 0.0`. Toda comparación de latencia basada en esa columna mide un cero sintético de relleno, no el tiempo real de ejecución del motor (que incluye `CUSUMAutoTuner` sobre 50 niveles de `drift_k`).

### 1.4 Brechas de Cobertura y Bugs Silenciosos en Módulos Huérfanos
Cinco módulos de `src/` carecen por completo de tests unitarios directos (`0` referencias en `tests/`):
1. [`src/quant_engine/auto_tuner.py`](../src/quant_engine/auto_tuner.py) (`CUSUMAutoTuner`)
2. [`src/quant_engine/auto_tuner_predictive.py`](../src/quant_engine/auto_tuner_predictive.py) (`PredictiveAutoTuner`)
3. [`src/quant_engine/symbolic.py`](../src/quant_engine/symbolic.py) (`SymbolicTranslator`) — **Contiene dos bugs funcionales verificados:**
   - En `get_numerical_fallback()` (línea 187), verifica `not pred.get('t_next')`, pero `PhysicsDiscoverer.extract_equations()` exporta las claves `['det_price_path', 'det_t_path', 'price_percentiles', 't_path', 'unstable', 'x_dot_next', 'x_next']` (nunca `'t_next'`). En consecuencia, **`get_numerical_fallback()` falla el 100% de las veces** devolviendo `"Datos numéricos no disponibles..."`.
   - En [`app.py`](../app.py) (líneas 165–168), `generate_analytical_solution()` recibe `p0 = log_returns[-1]` (sin escalar $\times 100$) y `v0 = v_smooth[-1]` (sin el Z-score local del régimen), integrando simbólicamente con condiciones iniciales dimensionalmente incompatibles con los coeficientes de `equations`.
4. [`src/components/quant_widgets.py`](../src/components/quant_widgets.py) (`QuantDashboard`) — **Contiene tres defectos funcionales verificados (`quant_widgets_* = True`):**
   - **Código muerto en el Radar de Fase (línea 247):** Verifica `'vol_percentiles' in pred`, clave que `PhysicsDiscoverer.extract_equations()` jamás exporta; la proyección futura en el espacio de fase nunca se renderiza (y además mezclaría `price_percentiles` en dólares con `smooth_price` en log-retornos).
   - **Marcadores CUSUM sobre acumulador reseteado (línea 291):** Calcula `trigger_y = [max(cusum_s_pos[idx], cusum_s_neg[idx]) for idx in cusum_triggers]`, pero [`src/quant_engine/nervous.py`](../src/quant_engine/nervous.py) (líneas 112 y 116) resetea `S_pos[i] = 0.0` / `S_neg[i] = 0.0` en el mismo índice `i` del quiebre, dibujando las cruces amarillas por debajo del umbral $H$.
   - **Ausencia de guarda `disable_norm` (línea 81):** Evalúa únicamente `if disable_returns:` (sin `or disable_norm:`), mientras `MarketLoader.prepare_quant_input()` entrega precios crudos cuando `disable_norm=True`; activar solo `disable_norm` dispara `np.exp(np.cumsum(raw_price))` con desbordamiento numérico.
5. [`src/ui/styles.py`](../src/ui/styles.py)

Además:
- En [`src/quant_engine/evaluator.py`](../src/quant_engine/evaluator.py) (líneas 55 y 108), si `tuner.run_search()` lanza una excepción dentro del bloque `try:` (ej. ventana corta `initial_window=3`), el `except Exception:` la captura pero la línea 108 referencia `best_drift` sin inicializar, abortando todo el Walk-Forward con `UnboundLocalError` (`evaluator_unbound_best_drift_on_tuner_failure = True`) en lugar de registrar `Validez = 'FALLO MATEMÁTICO'`.
- [`tests/test_cbe_e2e.py`](../tests/test_cbe_e2e.py) solo ejecuta las pruebas de contrato de columnas, serie corta, precios cero/negativos y `NaN`/`Inf` (Tiers 2 y 3) contra `Naive` (y parcialmente `ARIMA`), dejando a `WalkForwardEvaluator` (`Kinetopus`) sin validación de bordes ni esquema; asimismo, `test_tier4_sanity_script_integration` solo importa `notebooks_val.test_benchmark_sanity` sin invocar `main()`.
- [`tests/test_market_loader.py`](../tests/test_market_loader.py) realiza una descarga real de `"AAPL"` vía `yfinance` y, si falla la red (líneas 20–23), hace `return` silencioso marcando el test como `PASSED` sin haber ejecutado un solo `assert` sobre `prepare_quant_input()`.

### 1.5 Micro-Benchmarks de Cuellos de Botella Arquitectónicos
1. **`ProcessPoolExecutor` en Windows dentro de `SpectralAnalyzer.analyze()` ([`src/quant_engine/sensor.py`](../src/quant_engine/sensor.py), línea 119):**
   - Calcular dos FFT reales 1D de `1,000` puntos (`float64`) directamente en memoria tarda **`1.1586 ms`**.
   - Ejecutar `SpectralAnalyzer().analyze(arr_1000x2)` levantando subprocesos `spawn` de Python en Windows (que re-importan el entorno) tarda **`17,753.25 ms`** (**`15,323.0x` más lento**). Como `WalkForwardEvaluator` invoca `SpectralAnalyzer` dos veces por paso (en `CUSUMAutoTuner` y en el evaluador), este cuello de botella domina artificialmente la latencia en Windows.
2. **Bucle de predicción en `PhysicsDiscoverer.extract_equations()` ([`src/quant_engine/physics.py`](../src/quant_engine/physics.py), líneas 186–254):**
   - `150` pasos $\times$ `1,000` trayectorias vía `self.model.predict()` tarda **`3,798.60 ms`**, frente a **`110.94 ms`** evaluando exactamente la misma matriz polinómica `theta @ coefs.T` en NumPy `float64` puro (**`34.2x` de mejora directa** con diferencia numérica exacta `0.000e+00`).

---

## 2. Auditoría del Acoplamiento In-Sample Función-Precio (`SINDy R²` vs. Realidad Visual)

El usuario identificó empíricamente en la UI que valores altos de `SINDy R²` a menudo se acompañan de funciones cuya proyección visual no guarda relación con la trayectoria real del precio. La auditoría en `audit_pillar2_coupling()` demuestra que esta desconexión no es subjetiva: es el resultado matemático exacto de **seis mecanismos acumulativos**.

### 2.1 Los 6 Mecanismos que Invalidan `SINDy R²` como Métrica de Acoplamiento al Precio

#### Mecanismo 1: Espacio de Derivadas Algebraicas vs. Espacio de Trayectoria Integrada
En [`src/quant_engine/physics.py`](../src/quant_engine/physics.py) (línea 124), `self.model.score(x_scaled, t=t, x_dot=x_dot_scaled)` mide el $R^2$ de regresión estática a 1 paso sobre las derivadas analíticas del spline ($\dot{X} \approx \Theta(X)\Xi$), nunca el error de la curva integrada $\hat{P}(t)$ respecto a $P(t)$. En sistemas dinámicos, un sesgo constante de $10^{-3}$ en $\dot{r}$ es imperceptible en $R^2_{\dot{r}}$, pero al integrarse exponencialmente ($\hat{P}_t = P_0 \exp(\sum \hat{r}_k)$) produce una divergencia secular masiva.
- **Evidencia empírica (`78` ventanas móviles en `data_sintetica/btc_sintetico_2000.csv`):** La media de `SINDy R²` reportado es **`0.4603`** (con `R²_dr_only = 0.8941`), mientras que el $R^2$ real de la trayectoria integrada sobre el régimen activo es **`-1.4571`** y la mediana de concordancia visual de Lin (`Lin's CCC`) es **`0.0042`** (prácticamente cero). La correlación de rango de Spearman entre `SINDy R²` y la precisión real en precio in-sample es apenas **`+0.2061` ($p = 0.0703$, estadísticamente no significativa)**, y contra la precisión OOS en B1 es **negativa (`-0.2221`, $p = 0.0506$)**.

#### Mecanismo 2: Contaminación 50/50 con la Derivada del Volumen (`multioutput='uniform_average'`)
`pysindy` delega `model.score` en `sklearn.metrics.r2_score(..., multioutput='uniform_average')`, promediando al **50% exacto** el ajuste de $\dot{r}$ y el ajuste de $\dot{V}$:
$$R^2_{\text{SINDy}} = \frac{1}{2} R^2(\dot{r}, \hat{\dot{r}}) + \frac{1}{2} R^2(\dot{V}, \hat{\dot{V}})$$
- **Falso Positivo (`5_resorte_roto.csv`, modo financiero):** SINDy descubre `dr/dt = -0.00035 * 1` (**$R^2_{\dot{r}} = 0.0000$**, nulo acoplamiento dinámico al retorno), pero ajusta la curva del spline de volumen con **$R^2_{\dot{V}} = 0.999997$**, reportando en interfaz un engañoso **`SINDy R² = 0.5000`**.
- **Falso Negativo (`4_paracaidas_shock.csv`, modo clásico):** El volumen es constante ($V \equiv 1.0 \implies \dot{V} \equiv 0$). Aunque SINDy captura el precio con **$R^2_{\dot{P}} = +0.9830$** y trayectoria no amortiguada **$R^2_P = +0.99995$**, la varianza nula del canal de volumen penaliza `r2_score`, hundiendo el `SINDy R²` reportado a **`-11.7632`**.

#### Mecanismo 3: Ilusión de Sobre-Suavizado y Colapso de Nudos (`s / TSS` en `ContinuousBlender`)
En [`src/quant_engine/blender.py`](../src/quant_engine/blender.py) (líneas 47–54), el comentario asume explícitamente que la señal de entrada tiene **varianza unitaria (`1.0`)**:
```python
s = primary_period * len(y) * self.tol * 0.1
```
Sin embargo, [`MarketLoader.prepare_quant_input()`](../src/ui/market_loader.py) normaliza con Z-Score únicamente el volumen ($\text{Var}(V_z) = 1.0$), dejando `log_returns` en unidades crudas ($\text{Var}(r) \approx 4\times 10^{-4}$, es decir, **`2,500 veces menor`** que lo asumido por `s`).
- Cuando $s$ excede la suma ponderada de residuos cuadrados de un polinomio cúbico global, `scipy.interpolate.UnivariateSpline(..., k=3)` **elimina todos los nudos interiores (`0 interior knots`)** y degrada toda la ventana a **un único polinomio cúbico $a t^3 + b t^2 + c t + d$**.
- **Prueba de Ruido Blanco Puro (`30` semillas Monte Carlo de Caminata Aleatoria Geométrica sin deriva, $T=500$, $\sigma=2\%$):**
  - Relación media $s / \text{TSS}_r = \mathbf{47.3\times}$ la energía total de la serie.
  - Porcentaje de ventanas que colapsan a **`0` nudos interiores:** **`100.0%`** (`97.44%` en `btc_sintetico_2000.csv`).
  - Varianza real de retornos retenida por el spline: apenas **`0.698%`** (el `99.3%` de la señal es borrada).
  - Como ajustar una EDO lineal entre dos curvas cúbicas ultra-suaves siempre produce colinealidad algebraica local, **sobre ruido blanco puro el motor reporta `R²_dr_only` medio de `0.3104` y `SINDy R²` de hasta `0.4729`** (superando holgadamente el kill-switch de `0.05` en `physics.py:169`).

#### Mecanismo 4: Deriva Acumulativa por Pesos del Spline y Salto Discontinuo en la UI (`quant_widgets.py:84`)
En `blender.py:60-78`, los pesos EWMA inversos a la volatilidad instantánea ($w_t = 1 / (\sigma_{\text{local},t} + 10^{-6})$) sub-ponderan sistemáticamente las velas de alta volatilidad. A diferencia de un spline no ponderado, esto rompe la conservación de la suma ($\sum_{t} r_{\text{smooth},t} \neq \sum_{t} r_t$):
- Incluso re-anclando al inicio del régimen activo (`p_reg[0] * np.exp(np.cumsum(r_smooth[start_reg:]) - r_smooth[start_reg])`), en modo financiero (`disable_returns=False`) se obtiene `spline_price_r2 = -0.4110` en `2_resorte_armonico` (`SINDy R² = 1.0000`), `-18.9833` en `3_zorros_conejos` (`SINDy R² = 1.0000`) y `-199.0264` en `6_traicion_volumen` (`SINDy R² = 0.5357`), y una mediana de **`-0.1076`** en las `78` ventanas de `btc_sintetico_2000.csv`.
- **Peor aún en la interfaz real ([`QuantDashboard.render()`](../src/components/quant_widgets.py), líneas 84–103):** El Panel 1 **jamás dibuja la trayectoria in-sample de SINDy**; en `[0, T]` dibuja el spline de Capa 2 anclado una única vez en `t = 0` (`raw_price[0] * np.exp(np.cumsum(smooth_price))`) sin re-anclar en los quiebres CUSUM, y en `t = T+1` salta bruscamente a `raw_price[-1]` para lanzar la proyección futura de SINDy. En las `78` ventanas de `btc_sintetico_2000.csv`, esa curva realmente mostrada en pantalla tiene una **mediana de $R^2$ sobre el régimen activo de `-372.8080`** y un **salto vertical discontinuo mediano en $t = T$ de `1,845.31%`** respecto al precio spot `raw_price[-1]`.

#### Mecanismo 5: Inconsistencia Física Fit-vs-Rollout (`* 0.99` y Clipping `[-3, 3]`)
Durante el entrenamiento (`physics.py:137`), SINDy ajusta la EDO continua $\dot{x} = f(x)$ **sin amortiguamiento**. Pero durante la extrapolación determinista y estocástica (`physics.py:189, 238`), el integrador ejecuta:
$$x_{t+1} = \mathbf{0.99}\,x_t + f(x_t)\Delta t$$
Esto equivale a inyectar post-fit un término espurio $-0.01\,x / \Delta t$ que SINDy nunca vio al estimar coeficientes. En modo clásico (`disable_returns=True, disable_norm=True`), donde $x_0 = P(t)$ es el precio nominal (ej. $P \approx 500$), multiplicar $P_t$ por `0.99` resta artificialmente un `1%` del nivel nominal del activo en cada paso.

**Tabla 2.1 — Auditoría sobre los 6 Modelos Juguete (`data/toy_models/`) en Modo Físico Clásico (`disable_norm=True, disable_returns=True, poly_degree=2`):**

| Modelo Juguete | `SINDy R²` Reportado | $R^2_{\dot{P}}$ | $R^2_{\dot{V}}$ | Trayectoria $R^2_P$ **Sin `0.99`** (EDO Real) | Trayectoria $R^2_P$ **Con `0.99`** (Producción) | `Lin's CCC` Sin `0.99` $\to$ Con `0.99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_bala_cinematica.csv` | `+0.9404` | `+1.0000` | `0.0000` | **`+0.9999`** | **`-4.0284`** | `+1.0000` $\to$ **`+0.0067`** |
| `2_resorte_armonico.csv` | `+1.0000` | `+0.9999` | `+1.0000` | **`+0.9993`** | **`-12.9010`** | `+0.9996` $\to$ **`-0.1491`** |
| `3_zorros_conejos.csv` | `+0.9999` | `+0.9998` | `+0.9999` | `-37.5667` *(Euler $\Delta t=1$ inestable en EDO no lineal)* | `-78.2947` | `-0.1888` $\to$ `-0.0561` |
| `4_paracaidas_shock.csv` | **`-11.7632`** | `+0.9830` | `0.0000` | **`+0.9999`** | **`-3,251.2857`** | `+1.0000` $\to$ **`+0.0174`** |
| `5_resorte_roto.csv` | `+0.6570` | `+0.9879` | `+0.3261` | Diverge (`>1e8`) | `-1.5423` | `0.0000` $\to$ `+0.0054` |
| `6_traicion_volumen.csv` | `+0.1871` | `+0.3629` | `+0.0112` | `-104.3476` | `-1.1718` | `+0.1244` $\to$ `+0.3003` |

> **Nota de Auditoría sobre `notebooks_val/toy_model_validation.py`:** El script que genera la figura de recuperación exacta de juguetes **no importa `ContinuousBlender` ni `PhysicsDiscoverer`** (`toy_model_validation_script_uses_engine_classes = False`). En su lugar, utiliza `UnivariateSpline(..., s=N*(noise_std**2), k=4)` alimentado con la varianza exacta del ruido verdadero (*oráculo*), `include_bias=False`, `solve_ivp(RK45)` con paso fino y cero amortiguamiento `0.99`. Por ello, sus métricas no reflejan el comportamiento del pipeline productivo de `src/quant_engine/`.

#### Mecanismo 6: Selección In-Sample no Penalizada del Umbral de Esparsidad (`grid_thresholds`)
`PhysicsDiscoverer.extract_equations()` (`physics.py:107-130`) evalúa `grid_thresholds = [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001]` y escoge el umbral que maximiza `r2_score` in-sample sin penalizar el número de parámetros activos ($k$). Dado que relajar el corte STLSQ añade regresores y casi nunca reduce el $R^2$ ordinario in-sample:
- En las `78` ventanas de `btc_sintetico_2000.csv`, el motor selecciona `threshold <= 0.001` en **`74/78` ventanas (`94.87%`)**: `0.001` (`37`), `0.0005` (`25`), `0.0001` (`12`), `0.005` (`3`), `0.01` (`1`), y **`0` veces** `0.05` o `0.1`.
- En caminatas aleatorias puras, selecciona el umbral mínimo extremo `0.0001` el **`40.0%`** de las veces.

### 2.2 Benchmark Empírico de Métricas Candidatas de Acoplamiento Función-Precio

**Tabla 2.2 — Discriminación Señal Física vs. Ruido (`30 + 30` series) y Correlación en Ventanas de Mercado (`78` ventanas):**

| Métrica Evaluada | Media en EDO Real | Media en Random Walk | $d$ de Cohen (EDO vs RW) | AUROC (EDO vs RW) | Spearman $\rho$ vs Acoplamiento Precio In-Sample | Spearman $\rho$ vs Precisión OOS B1 | Diagnóstico Crítico |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SINDy R²` (Actual)** | `0.9951` | `0.1560` | `+8.207` | `1.0000` | `+0.2061` *(p=0.070)* | **`-0.2221`** *(negativa)* | Engañoso en precio: mide colinealidad de splines suaves y contamina 50% con $\dot{V}$. |
| **`R²_dr_only` (Solo canal $\dot{r}$)** | `0.9999` | `0.3104` | `+3.377` | `1.0000` | `+0.3369` *(p=0.003)* | `-0.2094` | Elimina contaminación de $\dot{V}$, pero sigue vulnerable a la ilusión de sobre-suavizado (`0.31` en ruido). |
| **`Spline_Price_R²`** | `-0.5852` | `0.3091` | `-1.409` | `0.1233` | `+0.0846` *(p=0.461)* | **`+0.2683`** *(p=0.018)* | Detecta cuándo el spline ponderado no destruyó el nivel de precio antes de SINDy; predice mejor OOS B1. |
| **`Traj_R²_Damped` ($\hat{P}$ vs $P$)** | `-0.7614` | `-2.7802` | `+0.786` | `0.5867` | **`+1.0000`** | `-0.2105` | Mide error cuadrático real en precio, pero no está acotado inferiormente ($-\infty$) ante desvíos de escala. |
| **`Coupling_Inv_NRMSE` ($\frac{1}{1+\text{NRMSE}_P}$)** | `0.4372` | `0.3934` | `+0.473` | `0.5867` | **`+1.0000`** | `-0.2105` | Acotado en $(0, 1]$, invariante a escala nominal del activo y monotónico con el error visual cuadrático. |
| **`Lin's CCC` ($\rho_c(\hat{P}, P)$)** | `0.3392` | `0.0921` | `+0.981` | `0.7433` | **`+0.4070`** *(p=0.0002)* | **`+0.0727`** *(no invierte)* | **Mejor métrica geométrica individual:** captura simultáneamente forma, fase, amplitud y sesgo de media en $[-1, 1]$. |

> **Por qué ninguna métrica alcanza `CCC > 0.9` en el pipeline actual incluso sobre EDOs reales:** Porque el rollout productivo aplica `* 0.99` post-fit y el spline de retornos carece de anclaje de media ($\sum r_{\text{smooth}} \neq \sum r$). Es decir, **`Lin's CCC` y `Inv_NRMSE` están diagnosticando fielmente que la trayectoria proyectada por el código actual realmente se desacopla del precio**, mientras que `SINDy R²` ocultaba el defecto reportando `0.9951`.

---

## 3. Auditoría de Métricas Predictivas Out-of-Sample (`unified_benchmark_db.csv`)

### 3.1 Paradoja de la Tasa Base Alcista (`Base Rate Fallacy`) y Verdadero `MCC`
Para auditar [`notebooks_val/unified_benchmark_db.csv`](../notebooks_val/unified_benchmark_db.csv) (`3,525` filas, `715` episodios por modelo en 6 activos diarios de 10 años) sin depender de descargas externas cambiantes de Yahoo Finance, `exact_reconstruct_market_signs()` reconstruye el signo exacto del mercado $\text{sign}(P_{t+5b} - P_t)$ mediante mínimos cuadrados no lineales con Jacobiano disperso sobre la malla sobredeterminada $15\times$ de `|Profit_B{b}|` y `Naive_MAPE_B{b}`.
- **Auto-verificación sobre ground truth conocido (`btc_sintetico_2000.csv`):** **`100.00%` de exactitud en `B1`, `100.00%` en `B10`, `100.00%` en `B30` y `100.00%` en `B60`** (`99.9359%` global sobre las `4,680` celdas).

**Tabla 3.1 — Tasa Base Alcista Empírica (`Always-Long`) vs. Desempeño de `Kinetopus` en `B30` (`150` días) por Activo:**

| Activo | Episodios | Múltiplo Precio 10y | Base Alcista `Always-Long` B30 (%) | `Kinetopus` CumHit B30 (%) | **Ventaja Real vs. `Always-Long` (pp)** | `Always-Long` Profit Medio B30 (%) | `Kinetopus` Profit Medio B30 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BTC-USD`** | `161` | `9.33x` | `54.66%` | `60.87%` | **`+6.21 pp`** | **`+27.07%`** | `+25.99%` |
| **`ETH-USD`** | `138` | `4.82x` | `55.80%` | `52.90%` | `-2.90 pp` | **`+35.65%`** | `+1.88%` |
| **`QQQ`** | `104` | `5.82x` | **`83.65%`** | `71.57%` | **`-12.08 pp`** | **`+12.89%`** | `+8.12%` |
| **`XLF`** | `104` | `2.06x` | **`69.23%`** | `56.31%` | **`-12.92 pp`** | **`+7.96%`** | `+1.00%` |
| **`MSFT`** | `104` | `8.65x` | **`84.62%`** | `70.30%` | **`-14.32 pp`** | **`+18.03%`** | `+8.84%` |
| **`GLD`** | `104` | `3.43x` | **`75.00%`** | `44.00%` | **`-31.00 pp`** | **`+8.40%`** | `+2.01%` |

**Tabla 3.2 — Matrices de Confusión Reconstruidas (Episodios Alineados sin Reciclaje Corrupto), Propensión Long, `Balanced Accuracy` y `True MCC` por Horizonte:**

> *Nota metodológica:* Para `ARIMA` en `B1` y `B10`, `unified_benchmark_db.csv` contiene `665` filas válidas porque incluye las `54` filas recicladas de `(XLF, ARIMA)` provenientes de `backtest_arima_.csv` (un corte histórico antiguo de 5 años donde `Profit_B1..B60` es `100% NaN` y los índices `Iteracion` no coinciden en fecha con la serie de 10 años del resto de modelos; véase §4.2). La Tabla 3.2 reporta el `CumHit` crudo (`665` filas) junto con las métricas direccionales exactas sobre los **`611` episodios alineados** (`Profit` no nulo), y compara cada modelo contra la tasa `Always-Long` **exactamente emparejada sobre sus propios episodios válidos** (`Skill vs Matched Long`). Asimismo, los cierres planos exactos ($\Delta P = 0$, `3` casos en `B1`) se identifican sin error de redondeo mediante el oráculo exacto `Naive CumHit == 1.0`.

| Horizonte | Modelo | $N_{\text{válido}}$ ($N_{\text{alin.}}$) | `CumHit` Crudo (`Alin.`) | `Hit` Condicional (No-Plano) | **Skill vs `Matched Long`** | `% Predicción Long` | `Flat` (`0`) | `(TP, FP, TN, FN)` | **True MCC** $[-1, 1]$ | **Balanced Acc.** | `Mean Profit` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** *(5d)* | `Always-Long` | `715` (`715`) | `57.48%` | `57.48%` | `0.00 pp` | `100.00%` | `0` | `(411, 301, 0, 0)` | `0.0000` | `50.00%` | `+0.58%` |
| **B1** *(5d)* | `LSTM` | `715` (`715`) | **`58.74%`** | **`58.99%`** | **`+1.26 pp`** | `71.49%` | `0` | `(314, 195, 106, 97)` | **`+0.1271`** | **`55.81%`** | **`+1.15%`** |
| **B1** *(5d)* | `Kinetopus` | `705` (`705`) | `54.18%` | `54.42%` | `-3.26 pp` | `65.38%` | `0` | `(272, 187, 110, 133)` | `+0.0436` | `52.10%` | `+0.85%` |
| **B1** *(5d)* | `Kinetopus_Orig` | `628` (`628`) | `54.14%` | `54.40%` | `-3.50 pp` | `61.12%` | `1` | `(229, 153, 111, 132)` | `+0.0555` | `52.74%` | `+0.71%` |
| **B1** *(5d)* | `ARIMA` | `665` (`611`) | `37.89%` (`40.92%`) | `58.14%` | `-17.51 pp` | `73.72%` | **`180`** | `(199, 118, 51, 62)` | `+0.0713` | `53.21%` | `+0.25%` |
| **B10** *(50d)* | `Always-Long` | `715` (`715`) | **`63.64%`** | `63.64%` | `0.00 pp` | `100.00%` | `0` | `(455, 260, 0, 0)` | `0.0000` | `50.00%` | **`+5.68%`** |
| **B10** *(50d)* | `LSTM` | `715` (`715`) | `61.82%` | **`61.82%`** | `-1.82 pp` | `79.16%` | `0` | `(374, 192, 68, 81)` | **`+0.0989`** | **`54.18%`** | `+5.27%` |
| **B10** *(50d)* | `Kinetopus` | `705` (`705`) | `57.02%` | `57.02%` | `-7.09 pp` | `65.39%` | `0` | `(305, 156, 97, 147)` | `+0.0587` | `52.91%` | `+4.05%` |
| **B10** *(50d)* | `Kinetopus_Orig` | `628` (`628`) | `56.53%` | `56.53%` | `-8.60 pp` | `62.74%` | `0` | `(265, 129, 90, 144)` | `+0.0580` | `52.94%` | `+3.71%` |
| **B10** *(50d)* | `ARIMA` | `665` (`611`) | `40.15%` (`43.54%`) | `61.72%` | `-18.99 pp` | `78.89%` | **`180`** | `(227, 113, 39, 52)` | `+0.0822` | `53.51%` | `+1.72%` |
| **B30** *(150d)* | `Always-Long` | `715` (`715`) | **`68.53%`** | `68.53%` | `0.00 pp` | `100.00%` | `0` | `(490, 225, 0, 0)` | `0.0000` | `50.00%` | **`+19.85%`** |
| **B30** *(150d)* | `LSTM` | `715` (`715`) | `65.87%` | `65.87%` | `-2.66 pp` | `80.56%` | `0` | `(411, 165, 60, 79)` | `+0.1237` | `55.27%` | `+13.40%` |
| **B30** *(150d)* | `Kinetopus` | `705` (`705`) | `59.15%` | `59.15%` | **`-9.65 pp`** | `64.54%` | `0` | `(326, 129, 91, 159)` | `+0.0831` | `54.29%` | `+9.18%` |
| **B30** *(150d)* | `Kinetopus_Orig` | `628` (`628`) | `59.08%` | `59.08%` | `-10.83 pp` | `61.15%` | `0` | `(283, 101, 88, 156)` | `+0.1038` | `55.51%` | `+7.70%` |
| **B30** *(150d)* | `ARIMA` | `611` (`611`) | `46.15%` | **`65.43%`** | `-22.26 pp` | `78.89%` | **`180`** | `(242, 98, 40, 51)` | **`+0.1324`** | **`55.79%`** | `+9.02%` |
| **B60** *(300d)* | `Always-Long` | `715` (`715`) | **`74.41%`** | `74.41%` | `0.00 pp` | `100.00%` | `0` | `(532, 183, 0, 0)` | `0.0000` | `50.00%` | **`+53.91%`** |
| **B60** *(300d)* | `LSTM` | `715` (`715`) | `66.99%` | `66.99%` | `-7.41 pp` | `81.40%` | `0` | `(439, 143, 40, 93)` | `+0.0491` | `52.19%` | `+22.56%` |
| **B60** *(300d)* | `Kinetopus` | `705` (`705`) | `55.89%` | `55.89%` | **`-18.72 pp`** | `61.42%` | `0` | `(324, 109, 70, 202)` | **`+0.0063`** | **`50.35%`** | `+4.71%` |
| **B60** *(300d)* | `Kinetopus_Orig` | `628` (`628`) | `57.32%` | `57.32%` | `-19.59 pp` | `59.08%` | `0` | `(293, 78, 67, 190)` | `+0.0589` | `53.43%` | `+5.69%` |
| **B60** *(300d)* | `ARIMA` | `611` (`611`) | `48.61%` | **`68.91%`** | `-26.35 pp` | `79.58%` | **`180`** | `(262, 81, 35, 53)` | **`+0.1469`** | **`56.67%`** | `+19.01%` |

**Tres revelaciones fundamentales emergen de las Tablas 3.1 y 3.2:**
1. **Ilusión de Alpha por deriva secular:** Los valores nominalmente altos de `CumHit` en `MSFT` (`70.30%`) y `QQQ` (`71.57%`) ocurren en series donde simplemente predecir `+1` acierta el **`84.62%`** y **`83.65%`** de las veces. En `B60`, el `True MCC` de `Kinetopus` es **`+0.0063`** (`Balanced Accuracy = 50.35%`, indistinguible del azar).
2. **Reinterpretación del caso `GLD`:** El oro subió en el **`75.00%`** de las ventanas de 150 días (`3.43x` en 10 años); el `44.00%` de `Kinetopus` se debe a emitir señales bajistas contra una tendencia alcista persistente (`-31.00 pp` bajo `Always-Long`).
3. **Castigo artificial de abstenciones (`sign(0) = 0`) en `ARIMA` y `Naive`:** Como `hit_cum = 1.0 if delta_pred_cum == delta_act_cum else 0.0`, cada vez que `pmdarima.auto_arima` selecciona parsimoniosamente un Paseo Aleatorio sin deriva `ARIMA(0,1,0)` (**`180` de `611` episodios alineados = `29.46%`**), `delta_pred_cum = 0.0` recibe automáticamente `CumHit = 0.0`. Cuando `ARIMA` sí emite señal direccional activa (`431` episodios), acierta **`58.14%` (B1), `61.72%` (B10), `65.43%` (B30) y `68.91%` (B60)**, superando a `Kinetopus` en **`True MCC` y `Balanced Accuracy` en los cuatro horizontes** (`+0.0713`, `+0.0822`, `+0.1324` y `+0.1469`, siendo el mejor modelo global en `True MCC` a medio y largo plazo).

### 3.2 Asimetría Estructural y Explosión de Media en `MAPE`
1. **No acotamiento superior:** $\text{MAPE} = \frac{100}{m}\sum |P_t - \hat{P}_t|/P_t$ está acotado en $\le 100\%$ cuando $\hat{P}_t \to 0^+$, pero diverge a $+\infty$ cuando $\hat{P}_t = P_0 \exp(\sum \hat{r})$ sobre-predice exponencialmente. En `B60`:
   - `Kinetopus`: Mediana = `42.38%`, **Media = `17,640.57%`**, P95 = `5,733.55%`, Máx = **`3,566,473.75%`** (`17.16%` de episodios superan `100%` MAPE).
   - `LSTM`: Mediana = `26.07%`, **Media = `21,737.08%`**, P95 = `931.71%`, Máx = **`15,091,951.20%`** (`17.20%` superan `100%` MAPE).
2. **Sesgo direccional intrínseco:** Incluso para el pronóstico plano `Naive` ($\hat{P} = P_0$), ante movimientos reales de magnitud idéntica $|\Delta P / P_0| \in [20\%, 40\%]$ en `unified_benchmark_db.csv`, `Naive_MAPE_B60` promedia **`22.66%` cuando el mercado sube** vs **`40.15%` cuando el mercado cae** ($\frac{r}{1+r}$ vs $\frac{r}{1-r}$). Optimizar `MAPE` recompensa sistemáticamente trayectorias amortiguadas hacia abajo.

### 3.3 Ceguera de Trayectoria en `Profit_B{b}` y Concentración por Activo
- **Riesgo de ruina intrahorizonte invisible:** `Profit_B{b}` evalúa únicamente el retorno entre $t$ y el cierre del bloque $b$, ignorando la trayectoria intermedia. Entre los **`394` episodios ganadores** de `Kinetopus` en `B60` (`Profit_B60 > 0`), el **`38.83%`** sufrió excursiones adversas intermedias superiores al **`-10%`** y el **`16.75%`** sufrió caídas superiores al **`-20%`** en bloques previos `B1..B59`.
- **Concentración de volatilidad sin ajuste por riesgo:** `BTC-USD` por sí solo explica el **`64.68%`** de la suma total de `Profit_B30` de `Kinetopus` a través de los 6 activos, dominando el promedio aritmético por su escala de volatilidad y no por mayor consistencia transversal.

### 3.4 Ausencia de Test de Ljung-Box en Código y Colapso del Cono Monte Carlo
1. **Teorema del Ruido Blanco no implementado:** Aunque [`docs/LOGICA_DEL_SISTEMA.md`](../docs/LOGICA_DEL_SISTEMA.md) (§3) define el test de **Ljung-Box ($p > 0.05$)** como *"la prueba de fuego de la tesis"* y [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) lista `statsmodels` como validador oficial, el escaneo de código confirma **`0` invocaciones a `ljung` o `acorr_ljungbox` en todo `src/` y `tests/`**. Al ejecutar `acorr_ljungbox(lags=[10])` en las `78` ventanas de `btc_sintetico_2000.csv`, solo el **`21.79%`** de los residuos del spline (`log_r - r_smooth`, Capa 2) y el **`28.21%`** de los residuos totales de retorno SINDy (`log_r - r_sindy`, Capa 4) superan $p > 0.05$ (**`78.21%` y `71.79%` rechazan ruido blanco**, confirmando estructura dinámica sin extraer).
2. **Descalibración crítica del Cono Estocástico Euler-Maruyama (`Layer 5`):** `WalkForwardEvaluator` fija `sigma_res_r=0, sigma_res_v=0` y jamás evalúa `price_percentiles`. Al auditar la cobertura empírica real del cono (`1,000` caminos con `sigma_res_r`, `sigma_res_v` reales) sobre `39` ventanas OOS de `btc_sintetico_2000.csv`:

| Horizonte | Cobertura Empírica del Cono **`[P5, P95]` (Nominal `90%`)** | Cobertura Empírica del Cono **`[P25, P75]` (Nominal `50%`)** | Ancho Medio `[P5, P95]` (% sobre Spot) |
| :---: | :---: | :---: | :---: |
| **B1 (`t+5`)** | **`16.22%`** *(sub-cobertura de `-73.8 pp`)* | **`5.41%`** | `23.72%` |
| **B10 (`t+50`)** | **`8.11%`** *(sub-cobertura de `-81.9 pp`)* | **`8.11%`** | `80.16%` |
| **B30 (`t+150`)** | **`0.00%`** *(colapso total)* | **`0.00%`** | `149.27%` |
| **B60 (`t+300`)** | **`0.00%`** *(colapso total)* | **`0.00%`** | `229.11%` |

> **Causa matemática:** La difusión de retornos en `physics.py:238` ($x_{t+1} = 0.99 x_t + f(x_t)\Delta t + \eta_t$) convierte el ruido en un proceso estacionario Ornstein-Uhlenbeck cuya varianza de estado satura rápidamente (además de ser truncada en `[-3, 3]`), mientras el centro determinista del cono deriva exponencialmente lejos del precio real.

---

## 4. Auditoría del Protocolo Walk-Forward, Fugas de Datos y `optimization_lab`

### 4.1 Solapamiento Masivo (`stride=20` vs. `horizon=300`) e Inferencia HAC
Con `stride = 20` y horizontes `H = 50, 150, 300`, dos episodios consecutivos comparten hasta **`280` de `300` velas futuras (`93.33%` de solapamiento)**, induciendo fuerte autocorrelación serial en los aciertos y violando el supuesto de ensayos independientes de Bernoulli.

**Tabla 4.1 — Re-evaluación Estadística con Corrección HAC Newey-West (Bartlett) y Test Diebold-Mariano Pareado:**

| Horizonte | Solapamiento | Autocorrelación Lag-1 ($\hat{\rho}_1$) | $N$ Nominal | Factor Inflación Varianza (`VIF`) | **$N_{\text{eff}}$ Efectivo** | $z_{\text{iid}}$ vs `50%` ($p$) | **$z_{\text{HAC}}$ vs `50%` ($p$)** | **Diebold-Mariano HAC vs `Always-Long`** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** *(5d)* | `0.00%` | `+0.0002` | `705` | `1.00x` | **`705.0`** | `+2.222` (`0.0131`) | `+2.239` (`0.0126`) | `-1.489` |
| **B10** *(50d)* | `60.00%` | `+0.3027` | `705` | `1.54x` | **`457.8`** | `+3.729` (`0.0001`) | `+3.078` (`0.0010`) | **`-2.593`** *(inferior p<0.01)* |
| **B30** *(150d)* | `86.67%` | `+0.5260` | `705` | `2.89x` | **`244.1`** | `+4.858` (`<0.0001`) | `+2.959` (`0.0015`) | **`-2.553`** *(inferior p<0.01)* |
| **B60** *(300d)* | **`93.33%`** | **`+0.5599`** | `705` | **`4.03x`** | **`174.9`** | `+3.126` (`0.0009`) | **`+1.599` (`0.0549 ns`)** | **`-4.354`** *(inferior p<0.0001)* |

- En `B60`, al corregir por solapamiento (`N_eff = 174.9`), `Kinetopus` **pierde incluso la significancia estadística al 5% frente a una moneda al aire (`p = 0.0549`)**.
- Frente al benchmark trivial `Always-Long`, el estadístico Diebold-Mariano HAC es **significativamente negativo en B10 (`-2.59`), B30 (`-2.55`) y B60 (`-4.35`)**.

### 4.2 Trazabilidad Contaminada en CSVs y Sesgo de Supervivencia (`Validez == 'OK'`)
1. **Contaminación por reciclaje parcial en `(XLF, ARIMA)`:**
   - Debido a `REUSE_EXISTING_DATA = True` en [`notebooks_val/run_benchmark.py`](../notebooks_val/run_benchmark.py) (líneas 50 y 127–140), el par `(XLF, ARIMA)` fue importado desde [`notebooks_val/backtest_arima_.csv`](../notebooks_val/backtest_arima_.csv) (`652 × 68`, un backtest antiguo de `5` años con `15` bloques sin `RMSE` ni `Profit`).
   - En consecuencia, en `unified_benchmark_db.csv`, `(XLF, ARIMA)` tiene solo **`54` filas** (vs `104` de los demás modelos), **`100.0%` de `NaN` en `B16..B60`, `RMSE_B1..B60` y `Profit_B1..B60`**, y un `Naive_MAPE_B1` medio de **`1.0739%`** incompatible con el **`1.7492%`** de la serie de `10` años evaluada por `Kinetopus`, `LSTM` y `Naive`.
2. **Sesgo de Supervivencia por filtrado `Validez == 'OK'`:**
   - `Kinetopus` aborta en `10/715` episodios (`1.40%`) y `Kinetopus_Original` aborta en **`87/715` episodios (`12.17%`)**, mientras `LSTM` y `Naive` completan `715/715` (`100%`).
   - Los episodios donde `Kinetopus_Original` falla tienen mayor volatilidad base (`Naive_MAPE_B1` medio baja de `2.9330%` en los `715` episodios a `2.8733%` en sus `628` supervivientes). Si los fallos matemáticos se imputan como pronóstico nulo (`CumHit = 0`), el `CumHit_B30` de `Kinetopus_Original` cae de `59.08%` a **`51.89%`** (y el de `Kinetopus` de `59.15%` a `58.32%`). Al evaluar sobre la intersección estricta de `628` episodios comunes válidos, la mediana `MAPE_B60` de `Kinetopus` baja de `42.38%` a `35.46%` — demostrando que las `77` iteraciones turbulentas adicionales explican casi `7` puntos de su mediana de error.

### 4.3 Fugas de Preprocesamiento, Efecto de Borde del Spline y Paridad de Ventana
1. **Pre-normalización fuera de ventana en [`app.py`](../app.py) (líneas 25–37 y 351):**
   - `MarketLoader.prepare_quant_input(df)` calcula media y desviación estándar global del volumen sobre todo el historial descargado antes de recortar `[-context_window:]` (diferencia máxima verificada de **`0.0975 σ`** en `btc_sintetico_2000.csv`). Además, el botón `Auto-Tune CUSUM Drift` (`app.py:351`) optimiza `k` sobre el `quant_df` completo ignorando el slider `context_window`.
2. **Mutación in-place y `bfill()` no causal en [`src/ui/market_loader.py`](../src/ui/market_loader.py) (líneas 74 y 84):**
   - `df.columns = [str(c).title() for c in df.columns]` muta el `DataFrame` del llamador in-place (`True` verificado).
   - `df = df.ffill().bfill()` propaga precios futuros hacia $t=0$ si existen `NaN` al inicio de la ventana (`bfill_leaks_future_on_leading_nan = True`).
3. **Inflación de Error `6.2x`–`6.3x` en el Borde Derecho Causal del Spline:**
   - Un spline cúbico suaviza sin desfase en el **interior** de $[0, T]$ porque utiliza observaciones futuras $(t+1 \dots T)$. Sin embargo, toda proyección predictiva arranca en el **extremo derecho causal $t = T$**, donde solo existe pasado.
   - Nuestro experimento controlado (`audit_pillar4_walkforward_and_optlab`) demuestra que el error absoluto medio (MAE) en el borde derecho causal $t = T$ respecto al interior se multiplica por **`6.20x` en velocidad** (`0.17311` $\to$ `1.07321`) y por **`6.32x` en aceleración** (`0.41136` $\to$ `2.59814`). SINDy entrena con derivadas interiores suaves (no causales) pero extrapola desde un estado final $x_{\text{scaled}}[-1]$ contaminado por error de borde `6.2x` mayor.
4. **Asimetría de ventana e información entre modelos en `run_benchmark.py`:**
   - `Kinetopus` y `LSTM` truncan el pasado a `context_window = 1,825` velas, mientras que `AutoARIMAWalkForwardEvaluator` carece de `context_window` y entrena sobre la ventana expansiva completa (hasta `3,350` velas). Asimismo, `Kinetopus` recibe `(Close, Volume)`, mientras `LSTM`, `ARIMA` y `Naive` operan exclusivamente con `Close`.

### 4.4 Auditoría Forense de `optimization_lab` (Fase 12 en `HEAD`)
Al auditar el código y las matrices guardadas en `HEAD` bajo `optimization_lab/`:

1. **Data Leakage OOS Directo en el Meta-Optimizer `"Real"` (`real_meta_optimizer_oos_leakage_confirmed = True`):**
   - Tanto `optimization_lab/fitness_tuner/training/real_market_pipeline.py` (entrenamiento de pesos) como `optimization_lab/fitness_tuner/validation/validation_suite.py` (validación supuestamente OOS) descargan **exactamente la misma lista de 50 tickers**, toman `df_raw.tail(2000)` y parten `train_len = 1850` / `df_val = df_clean.iloc[1850:]`.
   - Es decir, `real_fitness_equation_weights.csv` aprendió sus coeficientes Ridge regresando contra los retornos OOS de `iloc[1850:]` de esos 50 activos, y luego fue evaluado sobre ese mismo `iloc[1850:]` (explicando por qué `"Real"` tuvo `Mean MAPE = 26.41%` mientras `"Classic"` y `"Synthetic"` explotaron a `11,457,161%`).
2. **El propio `FitnessLearner` confirma que `SINDy R²` perjudica el OOS:**
   - Los pesos estandarizados aprendidos para `r2_train` son **negativos** tanto en sintético (**`-0.02408`**, `meta_r2 = 0.04204`) como en real (**`-0.03262`**, `meta_r2 = 0.08025`). Las métricas in-sample actuales apenas explican entre el **`4.2%` y el `8.0%`** de la varianza del desempeño OOS.
3. **Falsos Nombres Matemáticos y Discrepancias con [`docs/STATUS.md`](../docs/STATUS.md):**
   - `tda` ("True Directional Alpha") en `validation_suite.py:223` es simplemente `hit_ratio - 0.5`, sin restar la tasa base del activo.
   - `mcc_test` en `optimizer_pipeline.py:442` y `validation_suite.py:258` no es el Coeficiente de Correlación de Matthews, sino la **fracción de Kelly** $f^* = p - (1-p)/(W/L)$ (en `real_market_matrix.csv` oscila en `[-0.4006, +0.2330]`).
   - Contrario a lo afirmado en [`docs/STATUS.md`](../docs/STATUS.md) (*"Hit Ratio medio de ~54.7% en OOS y evitando las explosiones de error MAPE > 1e6%"*), en `fitness_tuner/results/real/validation_results.csv` (`150` filas = `50` activos $\times$ `3` modelos), `"Synthetic"` obtuvo **`53.23%`** de Hit Ratio medio y sufrió exactamente la **misma explosión de `Mean MAPE = 11,457,157.98%`** que `"Classic"` (`11,457,161.09%`).
   - Más importante aún: en `synthetic_validation_results.csv` (**`100` universos sintéticos sin sesgo alcista secular**), los tres métodos obtuvieron Hit Ratio **inferior al 50%**: `Classic = 49.16%`, `Real = 49.09%`, `Synthetic = 49.15%`.
4. **Bug de Escala y Término Omitido en `parameter_tuner/validation/tuner_utils.py`:**
   - `FitnessLearner.fit()` entrena Ridge sobre `X_scaled = StandardScaler().fit_transform(X)` con `['r2_train', 'complexity', 'regimes', 'regimes_sq']`, pero exporta los pesos estandarizados sin guardar `mean_` ni `scale_`.
   - `tuner_utils.compute_fitness_score()` multiplica esos pesos estandarizados directamente por las métricas **crudas sin escalar** y **omite por completo `regimes_sq`**. Sobre las `2,497` filas de `real_market_matrix.csv`, este bug degrada la correlación de Spearman a **`0.7986`** y selecciona un `drift_k` ganador distinto al verdadero modelo en el **`60.0%` (`30/50`)** de los activos (acuerdo de solo **`40.0%`**), causando que en `parameter_tuner/results/real/validation_results.csv` los modelos estáticos caigan a `49.88% – 49.89%` de Hit Ratio y `Real Static` produzca `MAPE = inf`.

---

## 5. Especificación de Referencia para KineTopus v2.1 (Estándar de Testing y Métricas)

Con esta línea base sellada, cualquier iteración hacia **v2.1** en `src/` y `app.py` deberá medirse contra el siguiente marco corregido:

### 5.1 Reemplazo de `SINDy R²`: Nueva Métrica de Acoplamiento Función-Precio (`Trajectory Coupling Score, TCS`)
1. **Alineación Física Previa (Requisito para que cualquier métrica sea coherente):**
   - Estandarizar `log_returns` a varianza unitaria antes de `ContinuousBlender.fit()` (o escalar $s = \text{tol} \cdot \sum (y - \bar{y})^2$ proporcionalmente a `TSS_y`) para erradicar el colapso a `0` nudos interiores, y anclar la media del spline por régimen para eliminar la deriva espuria en `np.exp(np.cumsum(r_smooth))`.
   - Eliminar la asimetría fit-vs-rollout: si se desea disipación hidrodinámica, estimar explícitamente el término disipativo dentro de la EDO (con restricción de estabilidad de Hurwitz $\partial \dot{r}/\partial r \le 0$) en lugar de inyectar `* 0.99` post-fit.
   - Reemplazar el grid search in-sample de `threshold` por **SINDy-BIC** ($\text{BIC} = N \ln(\text{MSE}_{\text{traj}}) + k \ln N$).
2. **Métrica Compuesta de Acoplamiento Visual In-Sample (`TCS` $\in [-1, 1]$):**
   Evaluar siempre la función **integrando el mismo operador de rollout sobre el régimen activo `[start_regime:end_regime]` en espacio de precio $P(t)$**, reportando:
   - **Primaria (Superposición Visual):** **Coeficiente de Concordancia de Lin (`Lin's CCC`, $\rho_c(\hat{P}, P)$)** — exige simultáneamente correlación de fase ($\rho \to 1$), igual amplitud ($\sigma_{\hat{P}} \approx \sigma_P$) y cero desplazamiento vertical ($\mu_{\hat{P}} \approx \mu_P$).
   - **Secundaria (Error Normalizado de Nivel):** **`MASE_P`** ($\frac{\text{MAE}(\hat{P}, P)}{\text{MAE}_{\text{RW}}(P)}$, donde `< 1.0` certifica menor error que una línea quebrada de paso 1) y **`Inv-NRMSE`** ($\frac{1}{1 + \text{RMSE}(\hat{P}, P)/\sigma_P}$).
   - Desacoplar por completo $R^2_{\dot{r}}$ de $R^2_{\dot{V}}$ en telemetría (prohibido promediar 50/50 con volumen).

### 5.2 Suite de Métricas Out-of-Sample sin Sesgo de Tasa Base
| Dimensión | Métrica Actual Defectuosa | Métrica Estándar Requerida en v2.1 |
| :--- | :--- | :--- |
| **Direccional** | `CumHit` vs `50%` y `tda = HR - 0.5` | **True MCC** $\in [-1, 1]$ (matriz $2\times 2$ real), **Balanced Accuracy** $\frac{\text{TPR}+\text{TNR}}{2}$, y **Excess Hit Ratio sobre `Always-Long` (`HR - BaseRate_Long`)** + reporte separado de tasa de abstención (`Flat%`). |
| **Magnitud Puntual** | `MAPE` (asimétrico y explosivo) | **`MASE`** (Mean Absolute Scaled Error vs Naive in-sample), **`RMSLE`** ($\sqrt{\frac{1}{H}\sum (\ln \hat{P}_{t+j} - \ln P_{t+j})^2}$, simétrico en retornos logarítmicos) y **`sMAPE`** acotado en $[0\%, 200\%]$. |
| **Económica / Riesgo** | `Profit_B{b}` puntual sin camino | Retorno neto de costos (`10 bps`/giro), **Max Adverse Excursion (MAE intrahorizonte)**, **Sharpe / Calmar Ratio** sobre retornos no solapados y normalización por volatilidad ex-ante (`Vol-Targeted Position`). |
| **Probabilística** | *Inexistente* (`sigma_res = 0` en CBE) | **Empirical Coverage Rate** en `[P5, P95]` (meta `90% ± 5%`) y `[P25, P75]` (meta `50% ± 5%`), **Winkler Interval Score** y **Pinball Loss / CRPS**, más **Gate Ljung-Box ($p > 0.05$)** real con `statsmodels`. |

### 5.3 Protocolo Walk-Forward e Infraestructura CI para v2.1
1. **Inferencia Estadística Válida:** Para horizontes largos (`H=150, 300`), reportar siempre **$N_{\text{eff}}$**, errores estándar **HAC Newey-West / Hansen-Hodrick** con truncamiento $L = \lceil H/S \rceil$ respetando fronteras por activo, y tests **Diebold-Mariano con corrección de Harvey-Leybourne-Newbold** tanto contra `Naive` como contra **`Always-Long`**. En optimización hiperparamétrica, usar **Purged & Embargoed Walk-Forward CV** (embargo $\ge H$ velas entre train/val y test final intocable).
2. **Contrato Único `BaseWalkForwardEvaluator` (`367+` columnas estrictas):** Clase base abstracta que imponga validación de entrada (`Close`, `NaN`/`Inf`, `horizon % blocks == 0`), mida `Latencia_ms` real con `time.perf_counter()`, preserve el esquema en series cortas, aplique `context_window` idéntico a todos los modelos (incluido `ARIMA`) e impute explícitamente un fallback `Naive` en una vista paralela *All-Episodes* para eliminar el sesgo de supervivencia por `FALLO MATEMÁTICO`.
3. **Higiene y Rendimiento:** Eliminar `ProcessPoolExecutor` en `SpectralAnalyzer` para matrices pequeñas (`N_features <= 4`, ganando **`15,323x`** en Windows), vectorizar el rollout polinómico en NumPy `float64` puro (ganando **`34.2x`**), eliminar el salto discontinuo del spline global en `QuantDashboard.render()` graficando también la trayectoria in-sample integrada de SINDy, fijar `test_market_loader.py` offline con fixtures deterministas y exigir `0 failed` en `pytest tests/` + ejecución limpia de `python scripts/audit_evaluation_system.py` antes de cualquier experimento v2.1.
