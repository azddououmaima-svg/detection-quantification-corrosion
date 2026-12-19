"""Filtre de zones : élimine les zones détectées qui ne ressemblent pas à de la rouille."""
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

import quantification
import segmentation
from pretraitement import pretraiter


def mesures_zones(img, pred):
    """Mesures de couleur et de texture de chaque zone du masque pred.
    Renvoie (tableau de mesures, numéros des zones, image des étiquettes)."""
    p = pretraiter(img)
    hsv, lab = cv2.cvtColor(p, cv2.COLOR_BGR2HSV), cv2.cvtColor(p, cv2.COLOR_BGR2LAB)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) // 16
    rug = segmentation.rugosite(img)
    n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    lignes, numeros = [], []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < quantification.SURFACE_MIN * pred.size:
            continue
        z = etiquettes == i
        x, y, w, h = stats[i, :4]
        glcm = graycomatrix(gris[y:y + h, x:x + w], [1], [0], levels=16, symmetric=True, normed=True)
        lignes.append({"surface %": 100 * z.mean(),
                       "S": hsv[..., 1][z].mean(), "V": hsv[..., 2][z].mean(),
                       "a": lab[..., 1][z].mean(), "b": lab[..., 2][z].mean(),
                       "rugosité": rug[z].mean(), "contraste L": lab[..., 0][z].std(),
                       "contraste GLCM": graycoprops(glcm, "contrast")[0, 0],
                       "homogénéité GLCM": graycoprops(glcm, "homogeneity")[0, 0]})
        numeros.append(i)
    return pd.DataFrame(lignes), numeros, etiquettes


def segmenter_avec_filtre(img, modele, colonnes, seuil=0.5):
    """Segmente la rouille, puis supprime les zones dont la probabilité d'être de la rouille < seuil."""
    img = segmentation.reduire(img)
    pred = segmentation.segmenter_rouille(img)
    mesures, numeros, etiquettes = mesures_zones(img, pred)
    if numeros:
        proba = modele.predict_proba(mesures[colonnes])[:, 1]
        for i, pr in zip(numeros, proba):
            if pr < seuil:
                pred[etiquettes == i] = False
    return pred