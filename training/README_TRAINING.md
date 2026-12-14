# Entrenamiento de los modelos

Esta guia explica como crear:

- `models/hog_svm.joblib`: el modelo que confirma personas erguidas;
- `models/posture_classifier.joblib`: el clasificador de postura
  (`standing` / `sitting` / `lying`).

El flujo optico no se entrena: se calibran sus umbrales con videos de la
habitacion real (ver la seccion 9).

## 1. Hace falta entrenar?

Depende de tu OpenCV:

| Caso | Que ocurre | Que hacer |
|---|---|---|
| OpenCV 4.x | El programa usa automaticamente el detector HOG+SVM de personas incluido en OpenCV. | Puedes arrancar sin entrenar. Entrena solo si quieres adaptarlo a tu camara. |
| OpenCV 5.x | OpenCV elimino `cv2.HOGDescriptor`. El pipeline sigue con MOG2 y geometria, pero la actividad queda "No confirmada". | Entrena una vez con esta guia. |

Comprobar:

```powershell
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'HOGDescriptor'))"
```

Si imprime `False`, no es un error del proyecto: es el motivo por el que existe
el entrenamiento propio.

## 2. GPU, CUDA y cuDNN: no son necesarios

Para **esta fase**:

- HOG se calcula con NumPy/OpenCV en CPU.
- `MOG2` corre en CPU.
- `LinearSVC` de scikit-learn corre en CPU.
- El modelo resultante es pequeno (un SVM lineal) y se ejecuta en CPU.

Por lo tanto:

- **No instales CUDA ni cuDNN para entrenar estos modelos.** No aportan
  velocidad aqui y pueden romper el entorno.
- Google Colab con runtime **CPU** es suficiente. Si Colab te asigna GPU, el
  entrenamiento igualmente usara CPU; no pasa nada.
- Una tarjeta NVIDIA no hace mas rapido `LinearSVC`, el HOG de este proyecto,
  el SVM/RandomForest de postura ni el flujo optico. En la seccion 10 dejo
  notas para una fase futura con modelos profundos.

## 3. Formato del dataset

El script espera dos carpetas:

```text
dataset/
├── positives/     # recortes de personas erguidas, cuerpo completo
└── negatives/     # imagenes del hogar/escena SIN personas
```

Opcionalmente, para una validacion separada:

```text
dataset/
├── val_positives/
└── val_negatives/
```

Reglas importantes:

- **Positivos**: la persona completa, de la cabeza a los pies, de pie o
  caminando. Idealmente con un poco de margen. Guarda JPG/PNG.
- **Negativos**: escenas sin personas. Cuanta mas variedad (sillas, cortinas,
  puertas, reflejos, mascotas, distintas luces), mejor.
- No mezcles frames casi identicos entre train y validacion: la metrica se
  inflaria. Si extraes frames de un video, separa por grabacion/fecha.
- El script remuestrea automaticamente ventanas de las imagenes negativas; no
  hace falta recortarlas a mano.
- Los positivos se redimensionan a 64x128. Si ya vienen normalizados (por
  ejemplo INRIA 96x160), usa `--positive-mode center`.
- Un modelo casero util suele necesitar **500-2000 positivos** y **500-1500
  imagenes negativas** (el script genera varias ventanas por negativa). Para una
  primera prueba, INRIA es el camino mas rapido.

### Opcion A: INRIA Person Dataset (recomendada para empezar)

INRIA ya trae imagenes positivas normalizadas y separacion oficial train/test.
El dataset pesa aproximadamente 970 MB.

En Linux/Colab:

```bash
cd /content
wget -c ftp://ftp.inrialpes.fr/pub/lear/douze/data/INRIAPerson.tar
tar -xf INRIAPerson.tar
find INRIAPerson -maxdepth 3 -type d | sort | head -40
```

En Windows (PowerShell, si tienes `curl` y `tar`):

```powershell
curl.exe -L -o INRIAPerson.tar ftp://ftp.inrialpes.fr/pub/lear/douze/data/INRIAPerson.tar
tar -xf INRIAPerson.tar
Get-ChildItem INRIAPerson -Directory -Recurse -Depth 2 | Select-Object FullName
```

Los nombres exactos pueden variar. Busca estas carpetas:

- positivos de train: `96X160H96/Train/pos` (o `train_64x128_H96/pos`);
- positivos de test: `70X134H96/Test/pos` (o `test_64x128_H96/pos`);
- negativos de train: `Train/neg`;
- negativos de test: `Test/neg`.

Si la descarga oficial falla, busca una copia de "INRIA Person Dataset" en
Kaggle/Hugging Face, sube el ZIP a Colab y extraelo. Usa las mismas carpetas.

Comando de entrenamiento (ajusta las rutas a las que existan):

```bash
python training/train_hog_svm.py \
  --positives "/content/INRIAPerson/96X160H96/Train/pos" \
  --negatives "/content/INRIAPerson/Train/neg" \
  --val-positives "/content/INRIAPerson/70X134H96/Test/pos" \
  --val-negatives "/content/INRIAPerson/Test/neg" \
  --positive-mode center \
  --no-flip \
  --samples-per-negative 6 \
  --output "/content/Judith/models/hog_svm.joblib"
```

`--positive-mode center` recorta la ventana central 64x128 de las imagenes
normalizadas. `--no-flip` evita duplicar positives porque las imagenes
normalizadas de INRIA ya incluyen espejos.

### Opcion B: datos de tu propia camara (mejor adaptacion)

1. Graba 3-5 minutos de la habitacion **vacia**, con luz natural/artificial y
   sin personas. Guarda algunos frames como negativos.
2. Graba 5-10 minutos de un adulto **consintiente** caminando y estando de pie,
   con la misma camara y angulo. Usa ropa y distancias variadas.
3. Extrae frames cada 0,5-2 segundos. Ejemplo con ffmpeg:

```bash
mkdir -p dataset/raw_negative dataset/raw_person
ffmpeg -i habitacion_vacia.mp4 -vf fps=1 dataset/raw_negative/frame_%05d.jpg
ffmpeg -i persona.mp4 -vf fps=2 dataset/raw_person/frame_%05d.jpg
```

Si no tienes ffmpeg, puedes usar VLC ("Guardar fotograma") o cualquier editor de
video.

4. Copia los frames vacios directamente a `dataset/negatives/`.
5. De los frames con persona, **recorta a mano** la persona completa y guarda
   cada recorte en `dataset/positives/`. No uses el frame completo como positivo:
   el SVM aprenderia el fondo y fallaria al cambiar de habitacion.
6. Separa una parte de las grabaciones para validacion:

```text
dataset/
├── positives/          # recortes de una grabacion/fecha
├── negatives/          # escenas de esa misma grabacion/fecha
├── val_positives/      # recortes de OTRA grabacion/fecha
└── val_negatives/      # escenas de OTRA grabacion/fecha
```

Comando local (Windows):

```powershell
python training\train_hog_svm.py `
  --positives dataset\positives `
  --negatives dataset\negatives `
  --val-positives dataset\val_positives `
  --val-negatives dataset\val_negatives `
  --samples-per-negative 6 `
  --output models\hog_svm.joblib
```

Si no pasas `--val-positives/--val-negatives`, el script separa aleatoriamente
un 20 %. Para datos propios es mejor usar validacion por grabacion separada.

## 4. Entrenamiento local en CPU

Desde la raiz del proyecto, en PowerShell:

```powershell
.\.venv\Scripts\python.exe training\train_hog_svm.py `
  --positives dataset\positives `
  --negatives dataset\negatives `
  --output models\hog_svm.joblib
```

Tiempos orientativos en CPU moderna:

- INRIA con ~1200 negativas x 6 ventanas: pocos minutos.
- Dataset propio de ~1000 positivos: segundos/minutos de extraccion HOG mas
  entrenamiento.

El script imprime:

- cantidad de muestras de train/validacion;
- accuracy, precision, recall, F1 y ROC-AUC;
- matriz de confusion;
- umbral de decision elegido;
- ruta del modelo y de un JSON con metricas.

## 5. Entrenamiento en Google Colab (paso a paso)

No hace falta GPU ni CUDA/cuDNN. Usa runtime CPU.

### 5.1 Preparar el proyecto

En tu PC, comprime el proyecto **sin** `.venv`, `dataset`, `logs` ni videos:

```powershell
Compress-Archive -Path main.py,config.py,requirements.txt,README.md,src,training,models `
  -DestinationPath Judith.zip -Force
```

Sube `Judith.zip` a tu Google Drive, por ejemplo a:

```text
Mi unidad/monitoreo/Judith.zip
```

### 5.2 Abrir Colab y montar Drive

Crea un notebook nuevo y ejecuta:

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 5.3 Copiar y descomprimir el proyecto

```python
!cp "/content/drive/MyDrive/monitoreo/Judith.zip" /content/Judith.zip
!mkdir -p /content/Judith
!unzip -q /content/Judith.zip -d /content/Judith
%cd /content/Judith
!ls
```

Si el ZIP tiene una carpeta interna, entra en ella (`%cd /content/Judith/Nombre`).

### 5.4 Instalar dependencias

```python
!pip install -q -r requirements.txt
```

Verifica versiones e imports:

```python
!python -c "import cv2, sklearn, pandas, joblib; print('cv2', cv2.__version__, 'sklearn', sklearn.__version__, 'pandas', pandas.__version__)"
```

Si Colab se queja de `cv2` por tener `opencv-python-headless` y
`opencv-python` a la vez, desinstala una de las dos o reinicia el runtime.
Para entrenar no se necesita GUI.

### 5.5 Descargar el dataset (opcion INRIA)

```python
%cd /content
!wget -c ftp://ftp.inrialpes.fr/pub/lear/douze/data/INRIAPerson.tar
!tar -xf INRIAPerson.tar
!find INRIAPerson -maxdepth 3 -type d | sort | head -40
```

Comprueba que existan las carpetas indicadas en la seccion 3. Si no, ajusta las
rutas del comando siguiente. Si prefieres usar Drive:

```python
!cp "/content/drive/MyDrive/monitoreo/INRIAPerson.tar" /content/
%cd /content
!tar -xf INRIAPerson.tar
```

### 5.6 Entrenar

```python
%cd /content/Judith
!python training/train_hog_svm.py \
  --positives "/content/INRIAPerson/96X160H96/Train/pos" \
  --negatives "/content/INRIAPerson/Train/neg" \
  --val-positives "/content/INRIAPerson/70X134H96/Test/pos" \
  --val-negatives "/content/INRIAPerson/Test/neg" \
  --positive-mode center \
  --no-flip \
  --samples-per-negative 6 \
  --output "/content/Judith/models/hog_svm.joblib"
```

### 5.7 Descargar el modelo a tu PC

```python
from google.colab import files
files.download("/content/Judith/models/hog_svm.joblib")
files.download("/content/Judith/models/hog_svm.metrics.json")
```

Guarda `hog_svm.joblib` en `C:\Users\user\Documents\Judith\models\`.
El JSON es opcional, pero sirve para revisar metricas.

### 5.8 Probar en local

```powershell
python main.py --source 0
```

El HUD debe mostrar `HOG: SVM propio`. Si muestra `SIN MODELO`, revisa que el
archivo este exactamente en `models/hog_svm.joblib` o pasa `--model`.

## 6. Opciones utiles del entrenamiento

| Opcion | Uso |
|---|---|
| `--positive-mode center` | Recorta el centro 64x128 (INRIA normalizado). |
| `--positive-mode resize` | Escala el recorte completo (datos propios). |
| `--samples-per-negative 6` | Ventanas aleatorias por imagen negativa. Sube a 10 si hay pocas negativas. |
| `--test-size 0.2` | Validacion aleatoria si no pasas carpetas val. |
| `--target-recall 0.9` | Elige el umbral que conserva al menos ese recall. |
| `--C 0.1` | Regularizacion del SVM. Prueba 0.01 o 1.0 si hace falta. |
| `--no-flip` | No aumenta con espejo horizontal. Usalo con INRIA normalizado. |
| `--max-iter 5000` | Iteraciones maximas de `LinearSVC`. |

## 7. Como leer las metricas

El modelo se entrena con etiqueta `1 = persona` y `0 = fondo`.

- **Recall** bajo: se pierden personas. Agrega positivos variados o baja
  `--target-recall`/usa otro umbral. En un monitor suele ser mas grave perder
  una persona que tener algun falso positivo.
- **Precision** baja: hay falsos positivos. Agrega negativos de tu habitacion
  (cortinas, sillas, reflejos, mascotas) y reentrena.
- **ROC-AUC** cercano a 0.5 indica que el modelo casi no distingue; revisa el
  dataset, etiquetas y que no haya frames duplicados entre train/val.
- Con INRIA es normal obtener metricas altas en su test, pero el rendimiento en
  una habitacion real puede ser menor. Lo importante es probar con la camara
  final y agregar datos propios.

El umbral guardado no es magico: puedes forzar otro desde `config.py` con
`PersonConfig.custom_score_threshold`. Si lo bajas, detectas mas personas y
aumentan los falsos positivos.

## 8. Verificacion rapida sin camara

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Las pruebas cubren HOG, geometria, actividad, MOG2, flujo Farneback/Lucas-
Kanade, estado pico+detencion, features y carga de modelos de postura, respaldo
heuristico y columnas del CSV del pipeline.

Y prueba los modelos con un video:

```powershell
.\.venv\Scripts\python.exe main.py --source "C:\ruta\prueba.mp4" --no-display `
  --max-frames 300 `
  --events-csv logs/events.csv `
  --features-csv logs/features.csv `
  --posture-model models/posture_classifier.joblib
```

Revisa que el HUD/CSV muestre detecciones y que el backend sea el esperado.

## 9. Clasificador de postura (SVM o RandomForest)

El clasificador estima `standing`, `sitting` o `lying` con 21 features de
geometria, velocidad y flujo optico. No detecta caidas por si solo: la caida se
estima con el patron de flujo (`fall_alert`). Un `lying` puede ser una cama o un
sofa; es una senal para revisar, no un diagnostico.

### 9.1 Recolectar ejemplos

Activa `features.csv` y graba sesiones variadas con una persona consentida:

```powershell
.\.venv\Scripts\python.exe main.py --source 0 --no-display `
  --features-csv logs/features.csv
```

Incluye, con la misma camara y angulo que usaras en produccion:

- de pie y caminando en distintas zonas de la habitacion;
- sentada en sillon/silla, con y sin respaldo;
- acostada en cama y, si es seguro, simulaciones de estar en el suelo;
- distinta ropa, luz, hora y distancia a la camara.

Etiqueta solo frames con `session_active=1` y `geometry_stale=0` (el script
descarta el resto por defecto). Evita etiquetar frames borrosos o donde la
persona esta parcialmente fuera de cuadro.

### 9.2 Etiquetar

Opcion A: agrega una columna `posture_label` al `features.csv` con valores
`standing`, `sitting` o `lying`. Se aceptan alias como `de pie`, `sentada`,
`acostada` o `tumbada`.

Opcion B (recomendada para no editar el CSV grande): crea `dataset/labels.csv`
con:

```csv
session_id,frame_index,posture_label
1,120,standing
1,121,standing
1,240,sitting
2,80,lying
```

`session_id` evita mezclar frames del mismo numero en grabaciones distintas.
Si no existe, el script une solo por `frame_index`; en ese caso usa un CSV por
video.

Importante: `session_id` se reinicia cada vez que arranca `main.py`. Para
etiquetar con un CSV aparte, usa **un `features.csv` por grabacion** (o reinicia
el archivo en cada corrida) y su `labels.csv` correspondiente; asi las claves
`session_id`/`frame_index` no se repiten entre grabaciones distintas. Si agregas
la etiqueta directamente a un unico CSV grande, este problema no aplica.

Sugerencia: etiqueta bloques de frames consecutivos y verifica visualmente en
el video que la etiqueta coincide con la postura real.

### 9.3 Entrenar

```powershell
.\.venv\Scripts\python.exe training\train_posture_classifier.py `
  --csv logs/features.csv `
  --labels-csv dataset/labels.csv `
  --model-type svm `
  --output models/posture_classifier.joblib
```

Para RandomForest:

```powershell
.\.venv\Scripts\python.exe training\train_posture_classifier.py `
  --csv logs/features.csv `
  --labels-csv dataset/labels.csv `
  --model-type random_forest `
  --n-estimators 300 `
  --output models/posture_classifier.joblib
```

El script:

- usa exactamente las mismas features que `src/posture.py`;
- separa train/validacion por `session_id` (`GroupShuffleSplit`) para no
  inflar las metricas con frames casi iguales;
- imprime accuracy, macro-F1, precision/recall por clase y matriz de confusion;
- guarda el modelo y un `.metrics.json` con el esquema y los metadatos.

Con datos reales, empieza con SVM RBF. Si las clases se confunden por
desbalance, prueba `--model-type random_forest` o ajusta `--C`, `--gamma` y
`--test-size`. Necesitas al menos 2 muestras por clase, pero para algo util
apunta a **cientos de frames por clase y varias sesiones**.

### 9.4 Probar el modelo

```powershell
.\.venv\Scripts\python.exe main.py --source 0 `
  --posture-model models/posture_classifier.joblib
```

El HUD mostrara `Fuente: SVM` o `RandomForest` y la confianza. Si un frame no
supera `PostureConfig.min_confidence` (0.45), la prediccion pasa a `unknown`.
La etiqueta visible se estabiliza con `PostureConfig.confirm_frames`.

Si no hay modelo, el monitor usa la heuristica geometrica y lo indica como
`Fuente: heuristica`. Para forzarla aunque exista un modelo:

```powershell
.\.venv\Scripts\python.exe main.py --source 0 --no-posture-model
```

### 9.5 Demo sintetica (solo integracion)

```powershell
.\.venv\Scripts\python.exe training\train_posture_classifier.py --demo `
  --output models/posture_demo.joblib
```

Genera datos artificiales y un modelo marcado como `synthetic_demo`. Sirve para
comprobar que el pipeline carga el `.joblib`, pero **no debe usarse con la
persona real**. Vuelve a entrenar con datos etiquetados de la habitacion.

### 9.6 Calibrar el flujo optico

No hay modelo que entrenar. Graba caidas simuladas **seguras** (sobre colchon o
con asistencia) y revisa en `features.csv` las columnas
`flow_vertical_body_heights_s`, `flow_peak_body_heights_s` y
`flow_fall_pattern`. Ajusta los umbrales sin tocar el codigo:

```powershell
.\.venv\Scripts\python.exe main.py --source 0 `
  --fall-peak-speed 1.60 --fall-stop-speed 0.35
```

Empieza con los valores por defecto y sube el pico si hay falsos positivos al
sentarse rapido; bajalo si las caidas reales no alcanzan el umbral. El flujo
puede fallar ante una caida hacia la camara, poca textura o movimiento de
camara. Revisa siempre la imagen antes de actuar.

## 10. Notas sobre NVIDIA, CUDA y cuDNN (solo fase futura)

No instales nada de esto para el modelo actual. Esta seccion es para cuando se
incorpore un modelo profundo (por ejemplo, estimacion de pose o deteccion de
caidas con PyTorch/TensorFlow).

Orden recomendado en un PC con NVIDIA:

1. Instala primero el driver NVIDIA y verifica:

   ```powershell
   nvidia-smi
   ```

2. Instala PyTorch con el wheel que corresponda a tu driver/CUDA. Los wheels de
   PyTorch ya incluyen las librerias CUDA/cuDNN necesarias; **no** hace falta
   copiar manualmente DLLs de cuDNN.

   ```powershell
   # Ejemplo generico; usa el comando actual de pytorch.org para tu caso
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```

3. Verifica:

   ```python
   import torch
   print(torch.cuda.is_available())
   print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
   ```

4. Si algo falla, revisa que driver, version de CUDA del wheel y Python sean
   compatibles. No mezcles instalaciones de CUDA Toolkit/cuDNN de distintas
   fuentes.

Para **este proyecto fase 1**, ignora esta seccion: CPU es suficiente.

## 11. Solucion de problemas

| Sintoma | Causa probable / solucion |
|---|---|
| `python no se reconoce` | Activa la `.venv` o usa `& .\.venv\Scripts\python.exe ...`. |
| `No se encontraron imagenes` | Ruta incorrecta o extension no soportada. Revisa con `Get-ChildItem`. |
| `Se necesitan al menos 2 imagenes` | El split aleatorio necesita >=2 por clase; usa carpetas val o agrega datos. |
| `No se pudo leer ...` | Algun PNG de INRIA esta dañado; el script lo omite. |
| Se queda sin memoria en Colab | Baja `--samples-per-negative`, usa menos imagenes o reinicia runtime. |
| Metricas perfectas pero falla en casa | Dataset poco variado o fuga train/val; usa validacion por grabacion separada. |
| El HUD sigue en `SIN MODELO` | El `.joblib` no esta en `models/` o `--model` apunta mal. |
| `joblib` advierte/falla al cargar | El archivo esta corrupto o fue creado con otra version; reentrena. |
| Se pierde la sesion de Colab | Vuelve a ejecutar; descarga el modelo a Drive apenas termine. |

## 12. Seguridad

`joblib.load` puede ejecutar codigo si el archivo es malicioso. Carga solo
modelos que entrenaste tu o que vienen de una fuente confiable. No publiques
videos ni el modelo si contienen datos sensibles de la persona monitoreada.
