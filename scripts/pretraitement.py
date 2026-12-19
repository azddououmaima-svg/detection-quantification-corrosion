"""Prétraitement des images : normalisation, contraste, filtrage."""
import cv2
import numpy as np


def normaliser_couleur(img, p=6):
    """Normalisation des couleurs (Shades of Gray ; p=1 : Gray World)."""
    x = img.astype(np.float64)
    moyennes = np.mean(x ** p, axis=(0, 1)) ** (1 / p)
    gains = moyennes.mean() / np.maximum(moyennes, 1e-6)
    return np.clip(x * gains, 0, 255).astype(np.uint8)


def pretraiter(img, normaliser=False):
    """CLAHE sur L (Lab) -> filtre bilatéral. Normalisation des couleurs optionnelle."""
    if normaliser:
        img = normaliser_couleur(img, p=6)
    L, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrastee = cv2.cvtColor(cv2.merge([clahe.apply(L), a, b]), cv2.COLOR_LAB2BGR)
    return cv2.bilateralFilter(contrastee, d=7, sigmaColor=50, sigmaSpace=50)