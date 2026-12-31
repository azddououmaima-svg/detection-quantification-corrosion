"""Démonstration pas à pas de la chaîne de traitement (vidéo).

Usage : python scripts/demo_pas_a_pas.py chemin/vers/image.jpg
Chaque étape s'affiche dans une fenêtre ; appuyer sur Entrée dans le terminal pour passer à la suivante.
"""
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

import classification
import quantification
import segmentation as seg
from pretraitement import pretraiter

TOTAL = 6


def etape(numero, titre, panneaux):
    """Affiche une étape : panneaux = liste de (image, sous-titre, mode)."""
    plt.close("all")
    fig, axes = plt.subplots(1, len(panneaux), figsize=(5.5 * len(panneaux), 5.5))
    axes = np.atleast_1d(axes)
    fig.suptitle(f"Étape {numero}/{TOTAL} : {titre}", fontsize=16)
    for ax, (img, sous_titre, mode) in zip(axes, panneaux):
        if mode == "rgb":
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        elif mode == "masque":
            ax.imshow(img.astype(float), cmap="gray", vmin=0, vmax=1)
        else:  # carte continue
            ax.imshow(img, cmap="magma", vmin=0, vmax=max(float(img.max()), 1e-6))
        ax.set_title(sous_titre, fontsize=12)
        ax.set_xticks([])      # garde un cadre visible autour de chaque image
        ax.set_yticks([])
    fig.tight_layout()
    plt.show(block=False)
    plt.pause(0.5)
    print(f"\n[{numero}/{TOTAL}] {titre}")


def suite():
    input("   -> Entrée pour l'étape suivante ")


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage : python scripts/demo_pas_a_pas.py chemin/vers/image.jpg")
    chemin = Path(sys.argv[1])
    brut = cv2.imread(str(chemin))
    if brut is None:
        raise SystemExit(f"Image illisible : {chemin}")

    # 1. Image réduite
    img = seg.reduire(brut)
    etape(1, "Image d'entrée (réduite)", [(img, f"{chemin.name} - {img.shape[1]}x{img.shape[0]} px", "rgb")])
    suite()

    # 2. Prétraitement
    pre = pretraiter(img, normaliser=seg.NORMALISER)
    etape(2, "Prétraitement : CLAHE + filtre bilatéral",
          [(img, "Avant", "rgb"), (pre, "Après", "rgb")])
    suite()

    # 3. Masques de couleur HSV et Lab
    hsv = cv2.cvtColor(pre, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(pre, cv2.COLOR_BGR2LAB)
    H, S = hsv[..., 0], hsv[..., 1]
    m_hsv = ((H <= seg.H_MAX) | (H >= 170)) & (S >= seg.S_MIN)
    m_lab = (lab[..., 1] >= seg.A_MIN) & (lab[..., 2] >= seg.B_MIN)
    union = m_hsv | m_lab
    assert np.array_equal(union, seg.masque_couleur(pre)), "Contrôle couleur : écart avec segmentation.py"
    etape(3, "Segmentation par la couleur : HSV, Lab, puis union",
          [(m_hsv, f"HSV : {quantification.pourcentage(m_hsv):.1f} %", "masque"),
           (m_lab, f"Lab : {quantification.pourcentage(m_lab):.1f} %", "masque"),
           (union, f"HSV OU Lab : {quantification.pourcentage(union):.1f} %", "masque")])
    suite()

    # 4. Texture LBP
    rug = seg.rugosite(img)
    texture = rug >= seg.RUGOSITE_MIN
    etape(4, "Critère de texture : rugosité LBP",
          [(rug, "Rugosité locale (LBP)", "carte"),
           (texture, f"Rugosité >= {seg.RUGOSITE_MIN} : {quantification.pourcentage(texture):.1f} % des pixels", "masque")])
    suite()

    # 5. Couleur ET texture, puis nettoyage morphologique
    avant = union & texture
    final = seg.nettoyer(avant)
    assert np.array_equal(final, seg.segmenter_rouille(img)), "Contrôle final : écart avec segmenter_rouille"
    etape(5, "Combinaison couleur ET texture, puis nettoyage morphologique",
          [(avant, f"Couleur ET texture : {quantification.pourcentage(avant):.1f} %", "masque"),
           (final, f"Après nettoyage : {quantification.pourcentage(final):.1f} %", "masque")])
    suite()

    # 6. Quantification et classification
    pct = quantification.pourcentage(final)
    zones = quantification.compter_zones(final)
    niveau = classification.niveau(pct)
    contours, _ = cv2.findContours(final.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    resultat = img.copy()
    cv2.drawContours(resultat, contours, -1, (0, 0, 255), 3)
    etape(6, "Quantification et classification",
          [(resultat, f"{pct:.1f} % | {zones} zone(s) | niveau {niveau}", "rgb")])
    print(f"   Surface corrodée : {pct:.1f} %")
    print(f"   Zones distinctes : {zones}")
    print(f"   Niveau de corrosion : {niveau}")
    input("\n   Fin de la démonstration. Entrée pour fermer ")
    plt.close("all")


if __name__ == "__main__":
    main()
