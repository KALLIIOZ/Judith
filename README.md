# Monitor de presencia, postura y caidas - Fase 1

Primera fase de un monitor para una persona mayor. Usa una camara fija y cinco
bloques de vision clasica:

1. **MOG2** para separar movimiento/persona del fondo, mantener presencia y
   detectar entrada/salida de escena.
2. **HOG + SVM** para confirmar que hay una persona erguida (de pie o
   caminando).
3. **Geometria de la silueta**: momentos de Hu, elipse ajustada, relacion de
   aspecto, inclinacion del torso y centroide.
4. **Flujo optico** (Farneback denso o Lucas-Kanade disperso) para medir la
   velocidad vertical; un pico descendente seguido de detencion se registra
   como posible caida.
5. **Clasificador de postura** (SVM o RandomForest) que usa geometria,
   velocidad y flujo para estimar de pie / sentada / acostada.

Todo el procesamiento es local. El proyecto **no es un dispositivo medico ni un
sistema de emergencias**; es una base tecnica para seguir iterando.


---

## Arquitectura

```text
Camara / video
      |
      v
VideoSource (timestamp real o de video)
      |
      v
MotionDetector (MOG2)  ->  movimiento, blobs, presencia, entrada/salida
      |
      v
PersonDetector (HOG + SVM)  ->  persona erguida confirmada
      |
      v
GeometryExtractor  ->  Hu, elipse, aspecto, torso, centroide
      |
      +--> OpticalFlowAnalyzer  ->  velocidad vertical, pico + detencion
      |
      +--> PostureClassifier    ->  SVM/RandomForest o heuristica
      |
      v
ActivityClassifier  ->  de pie / caminando / horizontal / no confirmada
      |
      +--> Visualizer (HUD, cajas, flecha de flujo y avisos)
      +--> AnalysisLogger (events.csv y features.csv opcional)
```

La sesion de presencia la abre MOG2. HOG puede mantenerla viva mientras siga
viendo a la persona; si ambos dejan de aportar evidencia durante el timeout, se
cierra la sesion y se registra la salida. El flujo optico y la postura se
calculan solo mientras hay una sesion y un sujeto.

---

## Requisitos e instalacion

- Python 3.10 o superior.
- Windows, Linux o macOS. En Windows conviene usar la `.venv` del proyecto.
- No hace falta GPU para esta fase.

```powershell
# Desde C:\Users\user\Documents\Judith
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloquea la activacion:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe main.py --source 0
```

### Importante: OpenCV 4 frente a OpenCV 5

- **OpenCV 4.x** incluye un detector HOG+SVM de personas ya entrenado
  (`cv2.HOGDescriptor`). El programa lo usa automaticamente si no hay modelo
  propio.
- **OpenCV 5.x elimino esa API historica.** El proyecto incluye su propia
  implementacion de HOG y entrenamiento con scikit-learn, pero necesita un
  modelo entrenado una vez. Sin modelo, MOG2, la geometria, el flujo optico y la
  postura heuristica siguen funcionando; la actividad de pie/caminando queda
  como **"No confirmada"**.

Comprobar la version:

```powershell
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'HOGDescriptor'))"
```

Si el resultado es `False` (OpenCV 5) y quieres usar HOG+SVM, sigue
[`training/README_TRAINING.md`](training/README_TRAINING.md). Tambien puedes
instalar OpenCV 4 en un entorno compatible si prefieres el detector incluido:

```powershell
pip install "opencv-python>=4.8,<5"
```

No es necesario instalar CUDA ni cuDNN en esta fase: HOG, MOG2, flujo optico,
`LinearSVC`, SVM/RandomForest de postura y scikit-learn corren en CPU. La guia
de entrenamiento explica el caso de una GPU NVIDIA para fases futuras.

---

## Uso rapido

### Camara en vivo

```powershell
python main.py --source 0
```

Teclas: `q` o `Esc` para salir. Cambia `0` por `1`, `2`... si tienes varias
camaras.

### Un archivo de video

```powershell
python main.py --source "C:\ruta\video.mp4"
```

### Sin ventana (servidor o prueba por lotes)

```powershell
python main.py --source "C:\ruta\video.mp4" --no-display `
  --max-frames 300 `
  --events-csv logs/events.csv `
  --features-csv logs/features.csv
```

### Guardar video anotado

```powershell
python main.py --source 0 --output output/monitor.mp4
```

### Usar un modelo HOG+SVM propio

El modelo se autoloada desde `models/hog_svm.joblib`. Tambien puedes indicarlo:

```powershell
python main.py --source 0 --model models/hog_svm.joblib
```

Para forzar el detector incluido en OpenCV 4 (ignorando el modelo propio):

```powershell
python main.py --source 0 --no-custom-model
```

### Clasificador de postura

El modelo se autoloada desde `models/posture_classifier.joblib`. Si no existe,
el monitor usa una regla geometrica y lo indica en el HUD (`Fuente: heuristica`).

```powershell
python main.py --source 0 --posture-model models/posture_classifier.joblib
```

Para desactivar el modelo y usar solo la heuristica:

```powershell
python main.py --source 0 --no-posture-model
```

### Flujo optico y caidas

El metodo por defecto es Farneback denso. Puedes elegir Lucas-Kanade disperso o
apagarlo:

```powershell
python main.py --source 0 --flow-method lk
python main.py --source 0 --flow-method none
python main.py --source 0 --no-flow
```

Los umbrales se pueden ajustar sin editar `config.py`:

```powershell
python main.py --source 0 --fall-peak-speed 1.8 --fall-stop-speed 0.35
```

### Opciones principales

| Opcion | Descripcion |
|---|---|
| `--source` | Camara (`0`), ruta de video o URL RTSP. |
| `--model` | Modelo `.joblib` de HOG+SVM. |
| `--no-custom-model` | No cargar el modelo HOG propio. |
| `--posture-model` | Modelo `.joblib` de postura (SVM o RandomForest). |
| `--no-posture-model` | No cargar el modelo de postura; usar heuristica. |
| `--flow-method` | `farneback`, `lk` o `none`. |
| `--no-flow` | Desactiva flujo optico y alertas de caida. |
| `--fall-peak-speed` | Pico descendente minimo (alturas de cuerpo/s). |
| `--fall-stop-speed` | Velocidad de detencion tras el pico. |
| `--events-csv` | CSV de eventos (por defecto `logs/events.csv`). |
| `--features-csv` | CSV opcional con una fila por frame. |
| `--output` | Video anotado `.mp4` o `.avi`. |
| `--no-display` | Procesar sin ventana. |
| `--max-frames` | Limite de frames (0 = todos). |
| `--width`, `--height`, `--fps` | Ajustes pedidos a la camara. |
| `--log-level` | `DEBUG`, `INFO`, `WARNING` o `ERROR`. |

---

## Que hace cada modelo

### MOG2: movimiento y presencia

`src/motion.py` aplica `cv2.createBackgroundSubtractorMOG2`. Despues:

- elimina sombras (valor 127 de MOG2);
- aplica apertura, cierre y dilatacion para unir partes del cuerpo;
- descarta blobs pequenos;
- agrupa blobs cercanos (torso, piernas, brazos);
- exige varios frames activos para confirmar presencia;
- conserva la presencia durante `absence_seconds` antes de declarar salida.

Durante `warmup_frames` no se reporta presencia para que el modelo de fondo se
estabilice. Una entrada se registra cuando MOG2 confirma presencia; una salida
cuando pasa el tiempo sin evidencia y HOG tampoco ve a la persona.

### HOG + SVM: persona erguida

`src/hog.py` implementa el descriptor HOG clasico:

- ventana 64x128 px;
- celdas 8x8, 9 bins de orientacion no firmada;
- bloques 2x2 celdas, paso de 1 celda, normalizacion L2-Hys;
- vector de 3780 caracteristicas.

`src/person.py` busca personas en las regiones de movimiento, con piramide de
escalas, puntua cada ventana con el SVM y aplica NMS. Se ejecuta cada
`detect_interval_frames` para no saturar la CPU y reutiliza detecciones durante
`detection_ttl_s`.

La ruta recomendada es un `LinearSVC` entrenado con
`training/train_hog_svm.py` y guardado con `joblib`. En OpenCV 4, si no existe
ese modelo, se usa el detector de personas incluido en OpenCV.

### Geometria: Hu, elipse, aspecto, torso y centroide

`src/geometry.py` limpia los contornos de la silueta y calcula:

- **Momentos de Hu**: 7 valores invariantes a rotacion/traslacion. En el CSV se
  guardan con transformacion logaritmica y signo, porque abarcan ordenes de
  magnitud muy distintos.
- **Elipse ajustada**: centro, ejes y angulo obtenidos con `cv2.fitEllipse`.
- **Relacion de aspecto**: ancho / alto de la caja de la silueta.
- **Inclinacion del torso**: PCA sobre los pixeles de la parte superior de la
  silueta. `0 deg` es erguido; valores cercanos a `+/-90 deg` indican una
  silueta horizontal.
- **Centroide**: primer momento de la mascara.
- **Fill ratio** y area de silueta como apoyo de calidad.

La etiqueta **"Postura horizontal"** se activa si el aspecto es >= 1.20. El
angulo del torso >= 65 grados solo refuerza el caso cuando el aspecto ya es al
menos 1.0 (evita falsos positivos por fragmentos verticales del blob). Si la
postura se mantiene 4 segundos, se registra una alerta heuristica. **No es un
detector de caidas validado.**

### Fusion de actividad

`src/activity.py` combina:

- HOG confirmando persona erguida;
- velocidad del centro del blob de movimiento, normalizada por la altura del
  cuerpo (alturas/s);
- geometria de la silueta.

Reglas principales:

- persona erguida + velocidad >= 0.18 alturas/s -> **Caminando**;
- una vez caminando, se mantiene hasta bajar de 0.12 alturas/s (histeresis),
  para no parpadear si la velocidad ronda la frontera;
- persona erguida + velocidad menor -> **De pie**;
- silueta horizontal sin HOG -> **Postura horizontal**;
- movimiento sin confirmacion HOG -> **No confirmada**;
- sin sesion -> **Sin presencia**.

Los cambios de etiqueta requieren `confirm_frames` para evitar parpadeos.

### Flujo optico: velocidad vertical y patron de caida

`src/optical_flow.py` calcula el desplazamiento entre frames consecutivos
dentro de la caja del sujeto:

- **Farneback (denso)**: flujo por pixel sobre una copia reducida del frame
  (`process_scale=0.5`, ancho maximo 640 px). Se usa la mediana dentro de la
  mascara de movimiento (o de la caja si la mascara no alcanza).
- **Lucas-Kanade (disperso)**: sigue esquinas con `calcOpticalFlowPyrLK` y usa
  la mediana del desplazamiento de los puntos rastreados.

El desplazamiento vertical se divide por el tiempo entre frames y por la
longitud corporal (lado mayor de la caja), quedando en **alturas de cuerpo por
segundo** (`flow_vertical_body_heights_s`). En imagen, Y crece hacia abajo:
una caida produce un valor positivo alto seguido de un valor cercano a cero.

El analizador mantiene un estado temporal:

1. Si la velocidad descendente supera `fall_peak_speed` (1.60 por defecto),
   guarda el pico candidato.
2. Si dentro de `fall_max_peak_age_s` (1.5 s) la velocidad baja de
   `fall_stop_speed` (0.35), confirma un **patron pico + detencion** y emite
   `fall_alert` (con cooldown `fall_alert_cooldown_s`, 6 s).
3. Si el pico no termina en detencion, se descarta.

La flecha del HUD muestra la direccion y velocidad del flujo medio. **Este
patron es heuristico**: no distingue una caida real de saltar, sentarse rapido
o un movimiento brusco de la camara, y puede fallar si la persona cae hacia la
camara (poco desplazamiento vertical en imagen) o si el cuerpo tapa la silueta.

### Clasificador de postura

`src/posture.py` construye un vector de 21 features con:

- relacion de aspecto y su logaritmo;
- angulo del torso (`cos` respecto de la vertical, tilt absoluto e indicador
  de dato faltante);
- `fill_ratio`, relacion de ejes de la elipse (e indicador de faltante);
- dimensiones relativas de la caja respecto del frame;
- velocidad del centro y velocidad/magnitud del flujo vertical (con indicador
  de flujo ausente);
- los 7 momentos de Hu en escala logaritmica.

Clases: `standing` (de pie/caminando), `sitting` (sentada) y `lying`
(acostada/en el suelo). El modelo se carga desde
`models/posture_classifier.joblib`; el bundle incluye la version del esquema y
los nombres exactos de las features, y la inferencia rechaza un modelo
incompatible. La etiqueta visible se estabiliza con `confirm_frames`.

Sin modelo entrenado se usa una regla conservadora: silueta ancha/inclinada
-> `lying`; HOG reciente -> `standing`; si no hay evidencia -> `unknown`. La
heuristica no distingue sentada. El estado guarda `posture_prediction` estable
y `posture_raw_prediction` instantanea; la confianza solo existe para modelos
entrenados.

**La postura no es una caida** y el modelo no certifica que alguien este en el
suelo: `lying` puede ser una cama o un sofa. Usa el flujo y el contexto para
revisar, no para decidir una emergencia automaticamente.

---

## Salidas

### `logs/events.csv`

Por defecto se abre en modo append; cada ejecucion agrega filas. Si quieres
empezar de cero, borra el archivo. Codificacion `utf-8-sig` para Excel.

Eventos:

| Evento | Significado |
|---|---|
| `session_start` | MOG2 confirma entrada/presencia. |
| `session_end` | Se perdio la evidencia de persona tras el timeout. |
| `activity_change` | Cambio estable entre de pie, caminando o horizontal. |
| `posture_change` | Cambio estable de postura (de pie / sentada / acostada). |
| `horizontal_alert` | Postura horizontal sostenida (heuristico). |
| `fall_alert` | Pico descendente + detencion por flujo optico (heuristico). |

Cada fila incluye la caja, aspecto, angulo del torso, centroide, elipse,
momentos de Hu, velocidad, flujo vertical, pico de flujo, postura y motivo de
la actividad.

### `logs/features.csv` (opcional)

Una fila por frame con las mismas features. Incluye columnas de flujo
(`flow_*`), prediccion de postura (`posture_prediction`, `posture_raw_prediction`,
`posture_confidence`, `posture_source`) y `session_id`. Es la base recomendada
para etiquetar y entrenar el clasificador de postura; puede crecer rapido, asi
que activalo solo durante la recoleccion o las pruebas.

---

## Configuracion

Todo esta en `config.py`. Los valores mas utiles para calibrar:

| Parametro | Efecto |
|---|---|
| `MotionConfig.var_threshold` | Sensibilidad de MOG2 al cambio de pixeles. |
| `MotionConfig.learning_rate` | Velocidad con que MOG2 aprende el fondo. Subirlo reduce fantasmas; bajarlo conserva mejor a una persona quieta. |
| `MotionConfig.min_area_ratio` / `min_area_px` | Tamano minimo de movimiento. |
| `MotionConfig.presence_frames` | Frames activos necesarios para confirmar entrada. |
| `MotionConfig.absence_seconds` | Cuanto se conserva la presencia sin movimiento. |
| `PersonConfig.detect_interval_frames` | Frecuencia de HOG; subirlo ahorra CPU. |
| `PersonConfig.custom_stride_cells` | Paso de la ventana HOG (1 = mas preciso, 2 = mas rapido). |
| `PersonConfig.custom_score_threshold` | Fuerza un umbral distinto al del modelo. |
| `ActivityConfig.walking_speed_threshold` | Velocidad para empezar a caminar. |
| `ActivityConfig.standing_speed_threshold` | Velocidad para dejar de caminar. |
| `ActivityConfig.horizontal_aspect_ratio` | Sensibilidad a postura horizontal. |
| `ActivityConfig.horizontal_alert_s` | Segundos antes de la alerta horizontal. |
| `ActivityConfig.exit_timeout_s` | Espera antes de cerrar sesion. |
| `OpticalFlowConfig.method` | `farneback` (denso), `lk` (disperso) o `none`. |
| `OpticalFlowConfig.process_scale` | Reduccion del frame para calcular flujo; bajarla ahorra CPU. |
| `OpticalFlowConfig.fall_peak_speed` | Pico descendente que inicia el patron de caida. |
| `OpticalFlowConfig.fall_stop_speed` | Velocidad considerada detencion tras el pico. |
| `OpticalFlowConfig.fall_alert_cooldown_s` | Tiempo minimo entre alertas de caida. |
| `PostureConfig.custom_model_path` | Ruta del clasificador de postura. |
| `PostureConfig.min_confidence` | Confianza minima para aceptar una clase del modelo. |
| `PostureConfig.confirm_frames` | Frames consecutivos para cambiar la postura estable. |
| `GeometryConfig.min_area_px` | Area minima de silueta para calcular geometria. |

Recomendacion: graba 2-3 minutos en la habitacion real, con y sin la persona,
ajusta los umbrales y recien despues conecta el monitor.

### Rendimiento en CPU

HOG se ejecuta cada `PersonConfig.detect_interval_frames` frames (4 por
defecto), solo dentro de las regiones de movimiento. Si la maquina no alcanza
el ritmo de la camara:

1. Sube `detect_interval_frames` a 6-10.
2. Cambia `custom_stride_cells` a 2 (mas rapido, menos preciso).
3. Baja `max_rois` o la resolucion pedida a la camara (`--width`, `--height`).
4. Mantén `--no-display` si solo te interesan los CSV.

No se necesita GPU para nada de esta fase.

---

## Entrenamiento de los modelos

La guia completa (HOG, postura, Google Colab y NVIDIA/CPU local) esta en
[`training/README_TRAINING.md`](training/README_TRAINING.md).

### HOG + SVM (persona erguida)

```powershell
python training/train_hog_svm.py `
  --positives dataset/positives `
  --negatives dataset/negatives `
  --output models/hog_svm.joblib
```

Luego:

```powershell
python main.py --source 0 --model models/hog_svm.joblib
```

### Clasificador de postura

Primero recolecta features con la persona haciendo movimientos variados:

```powershell
python main.py --source 0 --no-display `
  --features-csv logs/features.csv
```

Etiqueta frames como `standing`, `sitting` o `lying`, ya sea agregando una
columna `posture_label` al CSV o creando un `labels.csv` con
`session_id`, `frame_index` y `posture_label`. Despues:

```powershell
python training/train_posture_classifier.py `
  --csv logs/features.csv `
  --labels-csv dataset/labels.csv `
  --model-type svm `
  --output models/posture_classifier.joblib
```

Para RandomForest usa `--model-type random_forest`. Tambien puedes probar la
integracion sin datos reales (modelo sintetico de demostracion, **no usar en
produccion**):

```powershell
python training/train_posture_classifier.py --demo `
  --output models/posture_demo.joblib
```

El flujo optico no se entrena: se calibran sus umbrales con videos de la
habitacion real.

No hace falta CUDA/cuDNN. HOG, MOG2, Farneback, Lucas-Kanade, SVM y
RandomForest corren en CPU.

---

## Pruebas

```powershell
python -m unittest discover -s tests -v
```

Las pruebas no abren camara: validan HOG, geometria, velocidad/actividad,
entradas/salidas de MOG2, flujo Farneback y Lucas-Kanade, carga de un modelo de
postura y una corrida corta del pipeline con logs temporales.

---

## Estructura

```text
.
├── main.py                     # CLI y bucle principal
├── config.py                   # umbrales y rutas
├── requirements.txt
├── models/                     # hog_svm.joblib / posture_classifier.joblib
├── logs/                       # events.csv / features.csv
├── src/
│   ├── domain.py               # dataclasses compartidas
│   ├── video.py                # camara/archivo y VideoWriter
│   ├── motion.py               # MOG2 y presencia
│   ├── hog.py                  # descriptor HOG 3780 features
│   ├── person.py               # busqueda multiescala HOG + SVM
│   ├── geometry.py             # Hu, elipse, aspecto, torso, centroide
│   ├── optical_flow.py         # Farneback / Lucas-Kanade y patron de caida
│   ├── posture.py              # features y clasificador SVM/RandomForest
│   ├── activity.py             # velocidad y clasificacion con histeresis
│   ├── events.py               # CSV con pandas
│   ├── visualization.py        # cajas, elipse, flujo y HUD
│   └── pipeline.py             # orquestador
├── training/
│   ├── train_hog_svm.py        # HOG + SVM con scikit-learn + joblib
│   ├── train_posture_classifier.py  # SVM / RandomForest de postura
│   └── README_TRAINING.md      # guia detallada de ambos modelos
├── tests/
│   └── test_core.py
└── output/                     # videos anotados (opcional)
```

---

## Limitaciones importantes

- **No es un dispositivo medico ni reemplaza a un cuidador.** No hay llamadas de
  emergencia ni validacion clinica.
- HOG esta entrenado para personas **erguidas y de cuerpo completo**. Sentada o
  acostada puede no detectarse; para eso hace falta un modelo de pose/fall
  detection en una fase siguiente.
- MOG2 puede absorber a una persona que permanece completamente quieta durante
  mucho tiempo. HOG y la busqueda de continuidad pueden mantener la sesion si
  la sigue viendo erguida, pero una persona sentada inmóvil puede generar una
  "salida" incorrecta. El valor `MotionConfig.learning_rate` controla ese
  equilibrio: bajarlo conserva la silueta mas tiempo, pero deja "fantasmas"
  cuando la persona se va; subirlo limpia antes el fondo, pero pierde antes a
  quien esta quieto.
- Cambios de luz, cortinas, mascotas, reflejos y camaras en movimiento generan
  falsos positivos. Calibra con el cuarto real.
- La alerta de postura horizontal es **heuristica**; puede haber falsos
  positivos (por ejemplo, alguien recostado voluntariamente) y falsos negativos.
  Ademas, necesita unos 4 segundos de geometria fresca: si MOG2 absorbe la
  silueta antes (persona completamente inmóvil), la alerta no llega a
  dispararse. Es una limitacion conocida de esta fase, no un detector de
  caidas validado.
- La alerta de caida por flujo optico tambien es **heuristica**. Un pico
  descendente + detencion puede ocurrir al sentarse rapido, saltar, agacharse o
  por un movimiento brusco de la camara. Una caida hacia la camara puede
  producir poco desplazamiento vertical en la imagen y escaparse. Calibra
  `fall_peak_speed`/`fall_stop_speed` con videos reales y revisa siempre la
  imagen antes de actuar.
- El clasificador de postura solo es valido si se entrena con las features y la
  camara correctas. `lying` puede ser una cama, un sofa o una persona en el
  suelo; la geometria no distingue esos contextos. Un modelo de demostracion
  sintetico (`--demo`) no debe usarse para decisiones reales.
- La velocidad en alturas/s depende de la perspectiva de la camara. Ajusta el
  umbral si la camara esta muy alta o muy cerca.
- Privacidad: el video se procesa localmente, pero los CSV y videos guardados
  pueden contener informacion sensible. Protege el equipo, limita el acceso y
  pide consentimiento a la persona monitoreada.

## Siguientes pasos sugeridos

1. Seguimiento temporal de la persona (tracking) para suavizar cajas y sesiones.
2. Modelo de pose (por ejemplo, puntos corporales) para detectar sentada,
   acostada y caidas con mejor evidencia.
3. Recolectar features y etiquetas reales para entrenar y validar el
   clasificador de postura; calibrar el flujo con caidas simuladas seguras.
4. Zona segura/horarios y notificaciones locales.
5. Pruebas de campo con la persona y su cuidador antes de cualquier alerta real.
