"""Détection et quantification de la corrosion sur une image.

Usage : python scripts/main.py chemin/vers/image.jpg [--sortie dossier]
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # enregistre la figure sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np

import classification
import quantification
import segmentation


def analyser(chemin, sortie):
    """Analyse une image et enregistre la figure de résultat."""
    if not chemin.exists():
        raise SystemExit(f"Fichier introuvable : {chemin}")
    img = cv2.imread(str(chemin))
    if img is None:
        raise SystemExit(f"Image illisible : {chemin}")
    img = segmentation.reduire(img)
    masque = segmentation.segmenter_rouille(img)

    pct = quantification.pourcentage(masque)
    zones = quantification.compter_zones(masque)
    niveau = classification.niveau(pct)

    contours, _ = cv2.findContours(masque.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    resultat = img.copy()
    cv2.drawContours(resultat, contours, -1, (0, 0, 255), 3)      # contours de la corrosion en rouge

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax[0].set_title("Image")
    ax[1].imshow(masque, cmap="gray", vmin=0, vmax=1)
    ax[1].set_title("Masque de corrosion")
    ax[2].imshow(cv2.cvtColor(resultat, cv2.COLOR_BGR2RGB))
    ax[2].set_title(f"{pct:.1f} % | {zones} zone(s) | niveau {niveau}")
    for a in ax:
        a.axis("off")

    sortie.mkdir(parents=True, exist_ok=True)
    fichier = sortie / f"{chemin.stem}_resultat.png"
    fig.savefig(fichier, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"Image : {chemin.name}")
    print(f"Surface corrodée : {pct:.1f} %")
    print(f"Zones distinctes : {zones}")
    print(f"Niveau de corrosion : {niveau}")
    print(f"Résultat enregistré : {fichier}")


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description="Détection et quantification de la corrosion")
    parseur.add_argument("image", type=Path, help="chemin de l'image à analyser")
    parseur.add_argument("--sortie", type=Path, default=Path("sorties"), help="dossier de sortie")
    args = parseur.parse_args()
    analyser(args.image, args.sortie)