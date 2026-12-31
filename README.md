# Détection et quantification de la corrosion des surfaces métalliques

Mini-projet de Vision par Ordinateur (Sujet 21) — Master ISERT, FST Mohammedia.
Auteure : Oumaima AZDDOU. Encadrante : Pr. Ilham EL MOURABIT.

Le programme détecte les zones de rouille sur une image de surface métallique, mesure le
pourcentage de surface corrodée et le nombre de zones distinctes, puis classe le niveau de
corrosion en trois classes : faible, modérée, sévère.

## Méthode

1. **Prétraitement** (`scripts/pretraitement.py`) : CLAHE sur le canal L (correction d'éclairage),
   filtre bilatéral (filtrage). Une normalisation de couleur (Shades of Gray) est implémentée mais
   désactivée (`segmentation.NORMALISER = False`) : elle n'améliore pas l'IoU (0,381 avec, 0,394 sans, sur 60 images de validation) mais réduit un peu l'erreur sur le pourcentage (11,3 contre 13,3 points).
2. **Segmentation** (`scripts/segmentation.py`) : union des masques de couleur HSV et Lab, combinée
   (ET logique) à un critère de texture (rugosité LBP), puis ouverture et fermeture morphologiques.
3. **Quantification** (`scripts/quantification.py`) : pourcentage de surface corrodée (sur
   l'image entière) et nombre de zones connexes (surface minimale : 0,1 % de l'image).
4. **Classement** (`scripts/classification.py`) : faible (≤ 10 %), modérée (≤ 33 %), sévère (> 33 %).
   Seuils adaptés de l'échelle ASTM D610 (simplification en trois classes).

## Structure du dépôt

```
scripts/      code de l'application (main.py) et des modules
notebooks/    exploration, validation et évaluations (01 à 09)
sorties/      résultats chiffrés (CSV) et figures
exemples/     deux photographies pour tester le programme (obj34 : cas réussi, obj16 : échec)
requirements.txt
SOURCES_EXTERNES.txt   auteurs, liens et licences des images externes
```

Les fichiers `scripts/filtre.py` et `scripts/filtre2.py` correspondent à l'extension
(distinction rouille / peinture ou saleté de couleur proche). Ils ne sont **pas** utilisés par
`main.py` : le filtre n'a pas amélioré les résultats globaux (voir le rapport).

## Installation

Python 3.12 recommandé.

```
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
pip install -r requirements.txt
```

## Utilisation

Depuis la racine du dépôt :

```
python scripts/main.py exemples/obj34.jpeg
python scripts/main.py chemin/vers/image.jpg --sortie sorties
```

Le programme affiche le pourcentage de surface corrodée, le nombre de zones et le niveau,
et enregistre une figure `<nom>_resultat.png` (image, masque, contours) dans le dossier de sortie.

Démonstration pas à pas (une fenêtre par étape ; Entrée dans le terminal pour passer à la suivante) :

```
python scripts/demo_pas_a_pas.py exemples/obj34.jpeg
```

Étude d'ablation sur les 60 images de validation Virginia Tech (nécessite `dataset/`) :

```
python scripts/ablation_validation.py
```

## Reproduire les évaluations

Les notebooks s'exécutent **depuis le dossier `notebooks/`**, dans l'ordre 01 à 09.
Ils nécessitent le dossier `dataset/`, absent du dépôt (voir ci-dessous).
Le notebook 04 est un journal d'exploration (sa version finale est `scripts/segmentation.py`) :
ne pas l'exécuter en entier.

## Données

Le dossier `dataset/` n'est pas versionné.

- **Jeu public (Virginia Tech)** : Bianchi, E. et Hebdon, M. (2021), *Corrosion Condition State
  Semantic Segmentation Dataset*, Virginia Tech University Libraries, DOI 10.7294/16624663,
  https://data.lib.vt.edu/articles/dataset/Corrosion_Condition_State_Semantic_Segmentation_Dataset/16624663
  (440 images annotées : 396 Train, 44 Test). Article associé : Bianchi, E. et Hebdon, M. (2022),
  « Development of Extendable Open-Source Structural Inspection Datasets », *Journal of Computing
  in Civil Engineering*, 36(6), DOI 10.1061/(ASCE)CP.1943-5487.0001045.
  Licence : voir la page du jeu de données. L'arborescence attendue est vérifiée dans le notebook 01.
- **Photos personnelles** : 40 photos de surfaces métalliques prises par l'auteure, annotées
  avec Labelme (étiquette « rouille » ; annotation vide lorsqu'aucune rouille n'est annotée).
  Seules deux photos (obj34 et obj16) sont fournies dans `exemples/` ; les autres ne sont pas diffusées.
- **Images externes** (extension uniquement, jamais utilisées pour régler des seuils) :
  voir `SOURCES_EXTERNES.txt`.

## Protocole d'évaluation

- Virginia Tech : réglage sur 30 images Train, validation sur 60 autres images Train, jeu Test
  (44 images) évalué une seule fois.
- Photos personnelles : obj01 à obj15 pour le réglage (DEV), obj16 à obj40 pour le test.
- Métriques : IoU et F1 (moyennes des scores par image), erreur sur le pourcentage corrodé,
  matrice de confusion des niveaux.

## Résultats (programme principal, sans filtre)

| Jeu d'images | n | IoU | F1 | Erreur moyenne sur le % | Niveau correct |
|---|---|---|---|---|---|
| Virginia Tech, validation | 60 | 0,394 | 0,532 | 13,3 | 62 % |
| Virginia Tech, Test | 44 | 0,331 | 0,473 | 14,0 | 45 % |
| Photos personnelles, DEV | 15 | 0,572 | 0,716 | 5,1 | 80 % |
| Photos personnelles, TEST | 25 | 0,381 | 0,510 | 15,9 | 76 % |

L'IoU et le F1 des photos personnelles ne portent que sur les images contenant de la rouille
annotée : les 8 photos à annotation vide en sont exclues (IoU non défini).

Étude d'ablation (Virginia Tech, validation) : l'union HSV et Lab est la composante la plus
utile ; l'apport de la texture et du prétraitement n'est pas mesurable (`sorties/ablation_validation.csv`).

## Limites principales

- Les surfaces chaudes uniformes non métalliques (sable, bois, brique, peinture orange) sont
  parfois détectées comme de la rouille.
- Les niveaux sévères sont sous-estimés et les niveaux faibles sur-estimés sur Virginia Tech.
- Le pourcentage est calculé sur l'image entière, pas sur la seule surface métallique.
- L'extension (filtre par zones) n'a pas amélioré les résultats : voir le rapport.

## Livrables

- Rapport : fichier PDF à la racine du dépôt.
- Vidéo de démonstration : https://drive.google.com/file/d/1F359Lf9M6O9wA-Hcin5WqxzD513CJDxp/view?usp=sharing
