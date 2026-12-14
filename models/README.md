# Modelos

Esta carpeta esta vacia a proposito: el repositorio no incluye modelos
entrenados con datos de personas reales.

## HOG + SVM (persona erguida)

1. Sigue `training/README_TRAINING.md`.
2. Guarda el resultado como `models/hog_svm.joblib`.
3. Arranca con `python main.py --source 0`.

Tambien puedes pasar otra ruta con `--model`. Si no hay modelo y usas OpenCV 5,
MOG2, la geometria, el flujo optico y la postura heuristica siguen funcionando,
pero la actividad de pie/caminando queda como "No confirmada".

## Clasificador de postura (SVM o RandomForest)

1. Recolecta `features.csv` con `main.py --features-csv logs/features.csv`.
2. Etiqueta frames como `standing`, `sitting` o `lying` (columna
   `posture_label` en el CSV o un `labels.csv` aparte).
3. Entrena:

   ```powershell
   .\.venv\Scripts\python.exe training\train_posture_classifier.py `
     --csv logs\features.csv `
     --labels-csv dataset\labels.csv `
     --model-type svm `
     --output models\posture_classifier.joblib
   ```

   Para RandomForest usa `--model-type random_forest`.
4. Arranca con `python main.py --source 0` o indica otra ruta con
   `--posture-model`.

Si no existe `models/posture_classifier.joblib`, el monitor usa una regla
geometrica conservadora (silueta ancha -> acostada; HOG reciente -> de pie).
El flujo optico no requiere entrenamiento: sus umbrales se calibran en
`config.py` o con `--fall-peak-speed` / `--fall-stop-speed`.

Para una prueba rapida de integracion (modelo sintetico, **no usar en real**):

```powershell
.\.venv\Scripts\python.exe training\train_posture_classifier.py --demo `
  --output models\posture_demo.joblib
```
