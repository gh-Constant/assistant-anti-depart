"""Les chemins des fichiers du projet, calculés depuis ce fichier : les scripts marchent quel que soit le dossier
d'où on les lance."""
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent   # assistant/chemins.py → la racine du projet

DONNEES = RACINE / "data" / "telco_churn.csv"   # le jeu de données d'origine (IBM)
TRAIN = RACINE / "data" / "train.csv"           # 80 % des clients, pour entraîner (produit par 02_preparer_donnees.py)
TEST = RACINE / "data" / "test.csv"             # 20 % des clients, jamais vus : le portefeuille de l'assistant
MODELE = RACINE / "modele" / "modele.joblib"    # le modèle entraîné (produit par 03_entrainer_modele.py)
