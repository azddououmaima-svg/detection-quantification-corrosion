"""Évaluation de la chaîne complète sur un jeu d'images annotées."""
import cv2
import numpy as np
import pandas as pd

import classification
import quantification
import segmentation

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def scores(pred, ref):
    """IoU et F1 entre deux masques booléens."""
    tp = np.sum(pred & ref)
    fp = np.sum(pred & ~ref)
    fn = np.sum(~pred & ref)
    return tp / max(tp + fp + fn, 1), 2 * tp / max(2 * tp + fp + fn, 1)


def charger(dossier_images, dossier_masques, nom):
    """(image, masque) réduits, ou None si un fichier manque, est illisible
    ou si l'image et le masque n'ont pas la même taille."""
    chemins = [c for c in dossier_images.glob(f"{nom}.*") if c.suffix.lower() in EXTENSIONS]
    if not chemins:
        return None
    im = cv2.imread(str(chemins[0]))
    ref = cv2.imread(str(dossier_masques / f"{nom}.png"), cv2.IMREAD_GRAYSCALE)
    if im is None or ref is None or im.shape[:2] != ref.shape:
        return None
    return segmentation.reduire(im), segmentation.reduire(ref, masque=True) > 0


def evaluer(dossier_images, dossier_masques, noms, n_max=None):
    """Tableau image par image : IoU, F1, % annoté et détecté, zones, niveaux.
    Les images inutilisables (fichier absent, illisible, tailles différentes) sont signalées."""
    lignes, ignorees = [], []
    for nom in noms:
        paire = charger(dossier_images, dossier_masques, nom)
        if paire is None:
            ignorees.append(nom)
            continue
        image, ref = paire
        pred = segmentation.segmenter_rouille(image)
        iou, f1 = scores(pred, ref)
        p_ref, p_pred = quantification.pourcentage(ref), quantification.pourcentage(pred)
        lignes.append({"image": nom, "IoU": iou, "F1": f1,
                       "% annoté": p_ref, "% détecté": p_pred,
                       "zones annotées": quantification.compter_zones(ref),
                       "zones détectées": quantification.compter_zones(pred),
                       "niveau annoté": classification.niveau(p_ref),
                       "niveau détecté": classification.niveau(p_pred)})
        if n_max and len(lignes) == n_max:
            break
    if ignorees:
        print(f"{len(ignorees)} image(s) ignorée(s) : {ignorees[:5]}")
    return pd.DataFrame(lignes)