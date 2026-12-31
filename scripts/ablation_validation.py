"""Étude d'ablation sur les 60 images de validation Virginia Tech.

Les paramètres finaux de segmentation.py ne sont pas modifiés : on désactive des
composantes (couleur, texture, nettoyage, prétraitement) et on mesure IoU, F1 et
erreur sur le pourcentage sur exactement les mêmes images.
Usage (depuis la racine du projet) : python scripts/ablation_validation.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import evaluation
import quantification
import segmentation
from pretraitement import pretraiter

RACINE = Path("dataset/Virginia_Tech")
TRAIN = next((RACINE / "fichiers_originaux").glob("*/original/Train"))
MASQUES = RACINE / "masks" / "Train"
N_VALIDATION = 60

NOMS = [
    "1. HSV seul",
    "2. Lab seul",
    "3. HSV OU Lab",
    "4. HSV OU Lab + texture (LBP)",
    "5. (4) + nettoyage morphologique",
    "6. (5) + prétraitement = méthode complète",
    "7. Méthode complète sans texture",
    "8. Méthode complète sans nettoyage",
]

# Mêmes 60 images de validation que le notebook 05 (même tirage, mêmes exclusions)
tous = sorted(p.stem for p in MASQUES.glob("*.png"))
reglage = set(np.random.default_rng(0).choice(tous, 30, replace=False))
autres = np.random.default_rng(1).permutation([n for n in tous if n not in reglage])


def masque_hsv(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    return ((h <= segmentation.H_MAX) | (h >= 170)) & (s >= segmentation.S_MIN)


def masque_lab(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    return (lab[..., 1] >= segmentation.A_MIN) & (lab[..., 2] >= segmentation.B_MIN)


noms_params = ["H_MAX", "S_MIN", "A_MIN", "B_MIN", "RUGOSITE_MIN", "FENETRE", "NOYAU", "COTE_MAX", "NORMALISER"]
print("Paramètres finaux :", {k: getattr(segmentation, k, None) for k in noms_params})

lignes, ignorees = [], []
ecart_couleur = ecart_complet = 0
n = 0
for nom_img in autres:
    if n == N_VALIDATION:
        break
    paire = evaluation.charger(TRAIN / "images", MASQUES, nom_img)
    if paire is None:
        ignorees.append(str(nom_img))
        continue
    img, ref = paire
    n += 1

    p = pretraiter(img, normaliser=segmentation.NORMALISER)
    h_brut, l_brut = masque_hsv(img), masque_lab(img)
    brut_ou = h_brut | l_brut
    couleur_pre = masque_hsv(p) | masque_lab(p)
    texture = segmentation.rugosite(img) >= segmentation.RUGOSITE_MIN
    complet = segmentation.nettoyer(couleur_pre & texture)

    # contrôles : nos masques doivent être identiques à ceux du programme principal
    ecart_couleur += not np.array_equal(couleur_pre, segmentation.masque_couleur(p).astype(bool))
    ecart_complet += not np.array_equal(complet, segmentation.segmenter_rouille(img).astype(bool))

    variantes = {
        NOMS[0]: h_brut,
        NOMS[1]: l_brut,
        NOMS[2]: brut_ou,
        NOMS[3]: brut_ou & texture,
        NOMS[4]: segmentation.nettoyer(brut_ou & texture),
        NOMS[5]: complet,
        NOMS[6]: segmentation.nettoyer(couleur_pre),
        NOMS[7]: couleur_pre & texture,
    }
    p_ref = quantification.pourcentage(ref)
    for nom_v, m in variantes.items():
        iou, f1 = evaluation.scores(m, ref)
        lignes.append({"image": str(nom_img), "variante": nom_v, "IoU": iou, "F1": f1,
                       "erreur %": abs(quantification.pourcentage(m) - p_ref)})

tab = pd.DataFrame(lignes)
res = tab.groupby("variante")[["IoU", "F1", "erreur %"]].mean().reindex(NOMS)
res["IoU"], res["F1"], res["erreur %"] = res["IoU"].round(3), res["F1"].round(3), res["erreur %"].round(1)

print(f"\nImages évaluées : {n} | ignorées (taille image/masque différente) : {ignorees}")
print("Contrôle 1 - couleur HSV OU Lab identique à segmentation.masque_couleur : images en écart =", ecart_couleur)
print("Contrôle 2 - variante 6 identique à segmentation.segmenter_rouille : images en écart =", ecart_complet)
print("Contrôle 3 - variante 6 doit redonner IoU 0.394 / F1 0.532 (notebook 05)\n")
print(res.to_string())

res.to_csv("sorties/ablation_validation.csv")
tab.to_csv("sorties/ablation_validation_par_image.csv", index=False)
print("\nFichiers enregistrés : sorties/ablation_validation.csv et sorties/ablation_validation_par_image.csv")
