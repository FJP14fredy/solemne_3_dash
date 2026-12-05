"""Funciones compartidas por el cuaderno y el dashboard."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COUNTS = ["Administrative", "Informational", "ProductRelated"]
DURATIONS = [c + "_Duration" for c in COUNTS]
RATES = ["BounceRates", "ExitRates"]
NEW_FEATURES = ["TotalPages", "TotalDuration", "AvgProductTime", "ProductShare"]
NUMERIC = COUNTS + DURATIONS + RATES + ["SpecialDay"] + NEW_FEATURES
CATEGORICAL = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]
RAW_INPUTS = COUNTS + DURATIONS + RATES + ["SpecialDay"] + CATEGORICAL
MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITORS = ["Returning_Visitor", "New_Visitor", "Other"]
CODES = {"OperatingSystems": (1, 8), "Browser": (1, 13), "Region": (1, 9), "TrafficType": (1, 20)}


def add_features(df):
    df = df.copy()
    df["TotalPages"] = df[COUNTS].sum(axis=1)
    df["TotalDuration"] = df[DURATIONS].sum(axis=1)
    df["AvgProductTime"] = df.ProductRelated_Duration / df.ProductRelated.replace(0, np.nan)
    df["AvgProductTime"] = df.AvgProductTime.fillna(0)
    df["ProductShare"] = (df.ProductRelated / df.TotalPages.replace(0, np.nan)).fillna(0)
    return df


def make_pipeline(model, drop=(), extra=()):
    numeric = [c for c in NUMERIC if c not in drop] + list(extra)
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("modelo", model)])


def validate(df):
    """Devuelve (datos_limpios, errores). Si hay errores, datos_limpios es None."""
    missing = [c for c in RAW_INPUTS if c not in df.columns]
    if missing:
        return None, ["Faltan columnas: " + ", ".join(missing)]
    if len(df) == 0:
        return None, ["El archivo no contiene registros."]
    df = df[RAW_INPUTS].copy().reset_index(drop=True)
    errors = []

    def report(mask, column, rule):
        if mask.any():
            rows = ", ".join(str(i + 1) for i in np.where(mask)[0][:5])
            errors.append(f"{column}: {rule} (fila(s) {rows}).")

    empty = df.isna() | df.astype(str).apply(lambda s: s.str.strip() == "")
    for c in RAW_INPUTS:
        report(empty[c], c, "falta el valor; complételo")

    for c in COUNTS + DURATIONS + RATES + ["SpecialDay"] + list(CODES):
        values = pd.to_numeric(df[c], errors="coerce").astype(float)
        report(~np.isfinite(values) & ~empty[c], c, "debe ser un número (use punto decimal)")
        report(values < 0, c, "no puede ser negativo")
        if c in COUNTS:
            report(np.isfinite(values) & (values % 1 != 0), c, "debe ser un número entero")
        if c in RATES + ["SpecialDay"]:
            maximum = 1 if c == "SpecialDay" else 0.2
            report(values > maximum, c, f"debe estar entre 0 y {maximum}")
        if c in CODES:
            low, high = CODES[c]
            report(~empty[c] & ~values.isin(range(low, high + 1)), c, f"debe ser un entero entre {low} y {high}")
        df[c] = values

    df["Month"] = df.Month.astype(str).str.strip()
    report(~empty.Month & ~df.Month.isin(MONTHS), "Month", "use uno de: " + ", ".join(MONTHS))
    df["VisitorType"] = df.VisitorType.astype(str).str.strip()
    report(~empty.VisitorType & ~df.VisitorType.isin(VISITORS), "VisitorType", "use uno de: " + ", ".join(VISITORS))
    weekend = df.Weekend.astype(str).str.strip().str.lower()
    mapping = {"true": True, "false": False, "1": True, "0": False, "sí": True, "si": True, "no": False}
    report(~empty.Weekend & ~weekend.isin(mapping), "Weekend", "use TRUE o FALSE")
    for count, duration in zip(COUNTS, DURATIONS):
        report((df[count] == 0) & (df[duration] > 0), duration, f"hay tiempo registrado pero {count} es 0")
    if errors:
        return None, errors
    df["Weekend"] = weekend.map(mapping).astype(bool)
    for c in list(CODES) + COUNTS:
        df[c] = df[c].astype(int)
    return df, []
