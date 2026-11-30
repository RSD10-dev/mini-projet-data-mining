"""Validation du contrat de prédiction par lot."""
import pandas as pd
from src.models import predict_table
from src.preprocessing import FIELDS, NUM, raw_fields, sanitize


def predict_csv(model, source):
    table = pd.read_csv(source, nrows=20001)
    if not 1 <= len(table) <= 20000:
        raise ValueError("Le lot doit contenir entre 1 et 20 000 profils.")
    records = raw_fields(table)
    cleaned = sanitize(records, ratios=False)
    invalid = records[NUM].notna() & cleaned[NUM].isna()
    if invalid.any().any():
        row, column = next(zip(*invalid.to_numpy().nonzero()))
        raise ValueError(f"Profil {row + 1} : valeur invalide pour {NUM[column]}. Corrigez-la ou laissez la cellule vide.")
    if records[FIELDS].isna().all(axis=1).any():
        raise ValueError("Chaque profil doit contenir au moins un champ renseigné.")
    return predict_table(model, records)
