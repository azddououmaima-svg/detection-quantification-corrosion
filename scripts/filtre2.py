"""Filtre de zones amélioré : 9 mesures d'origine + 3 mesures d'image."""
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

import quantification
import segmentation
from pretraitement import pretraiter

COLONNES = ["surface %", "S", "V", "a", "b", "rugosité", "contraste L",
            "contraste GLCM", "homogénéité GLCM",
            "couverture image %", "variation couleur", "densité contours"]
COLONNES_FINALES = [c for c in COLONNES if c != "couverture image %"]   # modèle gelé (11 mesures)


def mesures_zones(img, pred):
    """Mesures de chaque zone de `pred`. Renvoie (liste de dictionnaires, liste de masques)."""
    p = pretraiter(img)
    hsv, lab = cv2.cvtColor(p, cv2.COLOR_BGR2HSV), cv2.cvtColor(p, cv2.COLOR_BGR2LAB)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gris16 = gris // 16
    contours = cv2.Canny(cv2.GaussianBlur(gris, (5, 5), 0), 50, 150) > 0
    rug = segmentation.rugosite(img)
    couverture = 100 * pred.mean()

    n, etiquettes, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    lignes, zones = [], []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < quantification.SURFACE_MIN * pred.size:
            continue
        z = etiquettes == i
        x, y, w, h = stats[i, :4]
        glcm = graycomatrix(gris16[y:y + h, x:x + w], [1], [0], levels=16, symmetric=True, normed=True)
        lignes.append({
            "surface %": 100 * z.mean(),
            "S": hsv[..., 1][z].mean(), "V": hsv[..., 2][z].mean(),
            "a": lab[..., 1][z].mean(), "b": lab[..., 2][z].mean(),
            "rugosité": rug[z].mean(), "contraste L": lab[..., 0][z].std(),
            "contraste GLCM": graycoprops(glcm, "contrast")[0, 0],
            "homogénéité GLCM": graycoprops(glcm, "homogeneity")[0, 0],
            "couverture image %": couverture,
            "variation couleur": np.hypot(lab[..., 1][z].std(), lab[..., 2][z].std()),
            "densité contours": contours[z].mean(),
        })
        zones.append(z)
    return lignes, zones


def segmenter_avec_filtre(img, modele, colonnes=COLONNES_FINALES, seuil=0.5):
    """Segmente la rouille, puis rejette les zones dont la probabilité d'être de la rouille < seuil."""
    img = segmentation.reduire(img)
    pred = segmentation.segmenter_rouille(img).astype(bool)
    lignes, zones = mesures_zones(img, pred)
    sortie = np.zeros_like(pred)
    if lignes:
        proba = modele.predict_proba(pd.DataFrame(lignes)[list(colonnes)])[:, 1]
        for z, pr in zip(zones, proba):
            if pr >= seuil:
                sortie |= z
    return sortie