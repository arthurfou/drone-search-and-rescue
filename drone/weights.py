"""Résolution des fichiers de poids : variable d'environnement FPV_*, sinon fichier à côté de ce module."""

import os
from pathlib import Path

DRONE_DIR = Path(__file__).parent


def weight_path(env_var, default_name):
    return Path(os.environ.get(env_var) or DRONE_DIR / default_name)
