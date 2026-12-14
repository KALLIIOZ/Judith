"""Monitor de presencia y postura para una persona mayor.

Fase 1: movimiento (MOG2), persona erguida (HOG + SVM), geometria de la silueta
(Hu, elipse, aspecto, inclinacion y centroide), flujo optico para estimar
caidas y clasificador de postura (SVM/RandomForest o heuristica).
"""

__version__ = "0.2.0"
