# Modelos

Esta carpeta esta vacia a proposito: el repositorio no incluye un modelo
entrenado con datos de personas reales.

Para habilitar HOG + SVM:

1. Sigue `training/README_TRAINING.md`.
2. Guarda el resultado como `models/hog_svm.joblib`.
3. Arranca el monitor con `python main.py --source 0`.

Tambien puedes pasar otra ruta con `--model`. Si no hay modelo y usas OpenCV 5,
MOG2 y la geometria siguen funcionando, pero la actividad quedara como
"No confirmada".
