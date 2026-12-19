"""Classement du niveau de corrosion à partir du pourcentage de surface corrodée."""

# Seuils adaptés de l'échelle ASTM D610 (pourcentage de surface rouillée, acier peint).
# Les trois classes sont une simplification de cette échelle de 11 grades, pas des
# catégories officielles de la norme :
#   grades 10 à 4 (jusqu'à 10 %)  -> faible
#   grades 3 et 2 (de 10 à 33 %)  -> modérée
#   grades 1 et 0 (plus de 33 %)  -> sévère
SEUIL_FAIBLE = 10.0
SEUIL_MODEREE = 33.0
NIVEAUX = ["faible", "modérée", "sévère"]


def niveau(pourcentage):
    """Niveau de corrosion ('faible', 'modérée' ou 'sévère') pour un pourcentage donné."""
    if pourcentage <= SEUIL_FAIBLE:
        return "faible"
    if pourcentage <= SEUIL_MODEREE:
        return "modérée"
    return "sévère"