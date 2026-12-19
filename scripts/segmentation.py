"""Segmentation de la rouille : couleur (HSV ou Lab) + texture (LBP) + morphologie."""
import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from pretraitement import pretraiter

# Paramètres retenus (réglés sur 30 images Train, validés sur 60 autres images Train)
COTE_MAX = 1000              # images réduites si leur plus grand côté dépasse 1000 pixels
H_MAX, S_MIN = 30, 80        # HSV : teinte <= 30 (ou >= 170) et saturation >= 80
A_MIN, B_MIN = 134, 126      # Lab : a >= 134 et b >= 126
RUGOSITE_MIN = 0.02          # texture : rugosité LBP minimale
FENETRE = 31                 # taille de la fenêtre de calcul de la rugosité
NOYAU = 7                    # taille du noyau morphologique
NORMALISER = False           # normalisation des couleurs (Shades of Gray) : testée, écartée (notebook 04)


def reduire(img, masque=False, cote_max=COTE_MAX):
    """Réduit l'image (plus grand côté <= cote_max) ; masque=True : sans interpolation."""
    h, w = img.shape[:2]
    f = cote_max / max(h, w)
    if f >= 1:
        return img
    return cv2.resize(img, (round(w * f), round(h * f)),
                      interpolation=cv2.INTER_NEAREST if masque else cv2.INTER_AREA)


def rugosite(img, fenetre=FENETRE, P=8, R=1):
    """Proportion locale de motifs LBP non uniformes (surface rugueuse)."""
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gris, P=P, R=R, method="uniform")
    return cv2.blur((lbp == P + 1).astype(np.float32), (fenetre, fenetre))


def masque_couleur(img_pretraitee):
    """Pixels de couleur rouille : HSV ou Lab."""
    hsv = cv2.cvtColor(img_pretraitee, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_pretraitee, cv2.COLOR_BGR2LAB)
    H, S = hsv[..., 0], hsv[..., 1]
    masque_hsv = ((H <= H_MAX) | (H >= 170)) & (S >= S_MIN)
    masque_lab = (lab[..., 1] >= A_MIN) & (lab[..., 2] >= B_MIN)
    return masque_hsv | masque_lab


def nettoyer(masque, noyau=NOYAU):
    """Ouverture (supprime les points isolés) puis fermeture (bouche les trous)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (noyau, noyau))
    m = cv2.morphologyEx(masque.astype(np.uint8), cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k).astype(bool)


def segmenter_rouille(img):
    """Image BGR -> masque booléen de la rouille (True = corrosion), à la taille réduite."""
    img = reduire(img)
    couleur = masque_couleur(pretraiter(img, normaliser=NORMALISER))
    texture = rugosite(img) >= RUGOSITE_MIN      # texture calculée sur l'image non filtrée
    return nettoyer(couleur & texture)