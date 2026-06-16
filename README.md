# FHN-UDE: Detección de arritmias con Ecuaciones Diferenciales Universales

Detección de latidos anómalos en ECG combinando un modelo generativo de la
morfología del latido normal —una **Universal Differential Equation** basada en
el oscilador de **FitzHugh-Nagumo (FHN) + una red neuronal**— con un detector de
**ritmo por intervalos RR**. Entrenado y evaluado sobre la *MIT-BIH Arrhythmia
Database*.

La idea central: el modelo aprende a **reconstruir** el latido normal; los latidos
ventriculares (V), de morfología anormal, dan un **error de reconstrucción** alto.
Los auriculares (A), en cambio, tienen morfología casi normal pero son
**prematuros**, así que se detectan por ritmo (RR). El detector final es híbrido.

---

## Estructura

```
fhnude/
  data.py        Carga local de MIT-BIH, preprocesamiento, segmentación, normalización
  model.py       FHNODE (FitzHugh-Nagumo + NN) y build_model. DTYPE global (float32)
  training.py    Entrenamiento en 4 fases + solver RK4 (_rk4_solve)
  detection.py   evaluate_beats (MSE de reconstrucción), umbral, métricas, ROC
  rhythm.py      Detector de prematuridad por intervalos RR
  plotting.py    Gráficos (plotly)
scripts/
  train_model.py       Entrena y guarda pretrained_params.pt
  finetune_beats.py    Fine-tuning adicional con latidos individuales
  final_eval.py        Evaluación de detección (in-sample)
  honest_eval.py       Evaluación honesta: umbrales en validación, métricas en test
  honest_eval_norm.py  Ídem + normalización del error por paciente
resultados.ipynb       Notebook con todo el análisis y figuras
pretrained_params.pt   Modelo entrenado (float32)
mitdb/                 Datos MIT-BIH (.dat/.hea/.atr)
```

---

## Instalación

```bash
pip install -r requirements.txt
```
Requiere `torch`, `numpy`, `scipy`, `wfdb`, `matplotlib`, `plotly`. El solver de la
ODE es un RK4 propio (`_rk4_solve`), sin dependencias de integración externas. Para
ejecutar el notebook por línea de comandos: `pip install nbconvert ipykernel`.

Los datos ya están en `mitdb/`. Se leen **localmente** (no se descargan de
PhysioNet en cada corrida).

---

## Cómo reproducir

```bash
# 1. Entrenar (genera pretrained_params.pt). ~40 min de cómputo en CPU.
python scripts/train_model.py

# 2. Evaluación honesta (umbrales fijados fuera del test, sin fuga):
python scripts/honest_eval.py        # error de reconstrucción crudo
python scripts/honest_eval_norm.py   # + normalización por paciente (recomendado)

# 3. Notebook completo con figuras:
jupyter nbconvert --to notebook --execute --inplace resultados.ipynb
# o abrirlo en Jupyter y ejecutar las celdas
```

---

## Método

1. **Preprocesamiento** (`data.py`): derivación II, filtro pasabanda 0.5–45 Hz y
   remoción de línea de base (filtro de mediana). Segmentación de latidos de 301
   muestras (120 antes y 180 después del pico R) y normalización robusta a [-1.8, 1.8].

2. **Modelo** (`model.py`): sistema dinámico de 2 variables (v, w) tipo
   FitzHugh-Nagumo donde una red neuronal (2→32→32→1, tanh) corrige la dinámica de
   `v`. Parámetros físicos (c, τ, a, b) entrenables. Precisión `float32`.

3. **Entrenamiento** (`training.py`) en 4 fases sobre el **latido promedio normal**:
   *multiple shooting* → Adam → L-BFGS → fine-tuning con latidos individuales. El
   solver de la ODE es un **RK4 de paso fijo** vectorizado (batch de latidos en una
   sola resolución).

4. **Detección**:
   - *Morfología* (`detection.py`): MSE de reconstrucción del latido (RK4,
     `n_segments=5`, **promedio por muestra**). Normalizado por paciente (z robusto
     con mediana/MAD) para que el umbral transfiera entre registros.
   - *Ritmo* (`rhythm.py`): índice de prematuridad = RR previo / mediana local de RR;
     `< umbral` ⇒ prematuro.
   - *Híbrido*: morfología-normalizada **o** ritmo.

---

## Resultados (honestos, fuera de muestra)

Entrenamiento: registros **100, 105**. Validación (fija umbrales): **108, 111, 114,
116, 118, 121, 124**. Test (métricas): **103, 106, 119, 200, 208, 210, 214, 219,
223, 233**. Todos disjuntos — sin fuga de datos.

**AUC en test (independiente del umbral):** Morfología-z **0.76** · Ritmo (RR) **0.90**

| Detector | Sens | Spec | Prec | F1 | SensV | SensA |
|---|---|---|---|---|---|---|
| Morfología-z (FHN) | 0.40 | 0.92 | 0.54 | 0.46 | 0.41 | 0.24 |
| Ritmo (RR) | 0.84 | 0.83 | 0.55 | 0.66 | 0.84 | **0.91** |
| **Híbrido (z-morf \| RR)** | **0.91** | 0.76 | 0.48 | 0.63 | **0.91** | **0.92** |

El híbrido detecta el **91% de las arritmias** (V y A) fuera de muestra.

---

## Hallazgos y decisiones de diseño

- **Más registros de entrenamiento empeoran la detección.** Entrenar con 9
  registros normales en vez de 2 bajó el AUC de 0.82 a 0.65: con más variedad el
  modelo se vuelve un reconstructor genérico que también ajusta bien los latidos
  anómalos. Menos es más → se entrena con **100 y 105**.
- **La agregación del error importa.** Promediar el MSE *por muestra* sobre todo el
  latido (en vez de promediar medias por segmento) subió el AUC de 0.70 a 0.82.
  `n_segments=5` es el óptimo (barrido).
- **El umbral absoluto del error no transfiere entre pacientes.** La escala del
  error de reconstrucción varía por sujeto; con umbral honesto la morfología cruda
  da sensibilidad ~6%. **Normalizar por paciente** (z robusto) lo arregla:
  sensibilidad sube a 40% y el umbral aterriza en la especificidad objetivo.
- **Las auriculares no son detectables por morfología** (su QRS es casi normal);
  son una anomalía de **ritmo**. El detector RR las captura (6% → 91%).
- **Cuidado con las métricas in-sample.** Calibrar el umbral sobre el propio test
  infla los resultados (la morfología pasaba de F1 0.36 "optimista" a 0.46 honesto
  *tras normalizar*, pero a 0.11 honesto *sin normalizar*). Las cifras de arriba se
  obtienen con umbrales fijados en un set de validación aparte.

---

## Limitaciones

- El FHN-UDE como detector por umbral es sensible a la variación entre pacientes;
  requiere normalización por sujeto para generalizar.
- La clase auricular tiene pocas muestras en el test (n=143): su sensibilidad tiene
  un intervalo de confianza ancho.
- El detector de ritmo asume picos R anotados/detectados correctamente; un detector
  de QRS con errores degradaría la prematuridad.

---

## Mejoras posibles

- Calibrar el z de morfología solo con una ventana inicial de latidos **normales
  confirmados** por paciente (en vez de mediana/MAD sobre todos), para recuperar
  parte del AUC.
- Validación cruzada por registro para estimar mejor la incertidumbre (sobre todo
  en la clase A).
