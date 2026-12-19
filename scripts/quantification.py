"""Quantification : pourcentage de surface corrodée et nombre de zones distinctes."""
import cv2
import numpy as np

SURFACE_MIN = 0.001   # une zone doit couvrir au moins 0,1 % de l'image pour être comptée


def pourcentage(masque, surface=None):
    """Pourcentage de pixels corrodés.

    surface : masque booléen du métal visible (si fourni, le % est calculé sur cette surface ;
    sinon sur l'image entière).
    """
    if surface is None:
        return 100 * masque.mean()
    return 100 * (masque & surface).sum() / max(surface.sum(), 1)


def compter_zones(masque, surface_min=SURFACE_MIN):
    """Nombre de zones corrodées distinctes (composantes connexes assez grandes)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8), connectivity=8)
    seuil = surface_min * masque.size
    return int(np.sum(stats[1:, cv2.CC_STAT_AREA] >= seuil))   # stats[0] = le fond