"""Vérifie la machine avant de lancer quoi que ce soit."""
import os
import shutil
import sys

import torch

print("Python      :", sys.version.split()[0])
print("PyTorch     :", torch.__version__)
print("CUDA dispo  :", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU         :", props.name, f"({props.total_memory / 1e9:.1f} Go)")
    import bitsandbytes
    print("bitsandbytes:", bitsandbytes.__version__)
print("HF_HOME     :", os.environ.get("HF_HOME", "non défini (les modèles iront sur C:)"))
print(f"Disque libre (dossier actuel) : {shutil.disk_usage('.').free / 1e9:.0f} Go")
if not torch.cuda.is_available():
    sys.exit("\nERREUR : pas de GPU détecté. Réinstallez PyTorch avec CUDA (voir README).")
print("\nTout est prêt.")
