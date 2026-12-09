"""Calendrier tunisien : Ramadan, Aïds, soldes, rentrée, été, heures de pointe.

Les dates religieuses suivent le calendrier lunaire (dates officielles en Tunisie,
à +/- 1 jour près selon l'observation du croissant).
"""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

# (début, fin) inclusifs
RAMADAN = {
    2022: (date(2022, 4, 2), date(2022, 5, 1)),
    2023: (date(2023, 3, 23), date(2023, 4, 20)),
    2024: (date(2024, 3, 11), date(2024, 4, 9)),
    2025: (date(2025, 3, 1), date(2025, 3, 29)),
    2026: (date(2026, 2, 18), date(2026, 3, 19)),
    2027: (date(2027, 2, 8), date(2027, 3, 9)),
}
AID_FITR = [date(2022, 5, 2), date(2023, 4, 21), date(2024, 4, 10), date(2025, 3, 30), date(2026, 3, 20), date(2027, 3, 10)]
AID_ADHA = [date(2022, 7, 9), date(2023, 6, 28), date(2024, 6, 16), date(2025, 6, 6), date(2026, 5, 27), date(2027, 5, 16)]
AID_WINDOW_DAYS = 3   # effet "fête" de J-3 à J+3


def is_ramadan(d: date) -> bool:
    r = RAMADAN.get(d.year)
    return bool(r and r[0] <= d <= r[1])


def _near(d: date, days: list[date], window: int = AID_WINDOW_DAYS) -> bool:
    return any(abs((d - x).days) <= window for x in days)


def is_aid(d: date) -> bool:
    return _near(d, AID_FITR) or _near(d, AID_ADHA)


def is_soldes(d: date) -> bool:
    """Soldes d'hiver (~1er fév -> 15 mars) et d'été (~1er août -> 15 sept)."""
    md = (d.month, d.day)
    return (2, 1) <= md <= (3, 15) or (8, 1) <= md <= (9, 15)


def is_rentree(d: date) -> bool:
    """Rentrée scolaire : 1er -> 20 septembre."""
    return d.month == 9 and d.day <= 20


def is_summer(d: date) -> bool:
    return d.month in (7, 8)


# ---------------------------------------------------------------------------
# Autres occasions tunisiennes
# ---------------------------------------------------------------------------
# Fêtes religieuses lunaires (dates officielles approximatives, ± 1 jour selon le croissant)
MOULED = [date(2022, 10, 8), date(2023, 9, 27), date(2024, 9, 15), date(2025, 9, 4), date(2026, 8, 25), date(2027, 8, 14)]
RAS_EL_AM_HIJRI = [date(2022, 7, 30), date(2023, 7, 19), date(2024, 7, 7), date(2025, 6, 26), date(2026, 6, 16), date(2027, 6, 6)]

# Fêtes nationales à date fixe (mois, jour)
NATIONAL_DAYS = {
    (1, 1): "Nouvel an", (1, 14): "Fête de la Révolution", (3, 20): "Fête de l'Indépendance",
    (4, 9): "Journée des Martyrs", (5, 1): "Fête du Travail", (7, 25): "Fête de la République",
    (8, 13): "Fête de la Femme", (10, 15): "Fête de l'Évacuation",
}

# Calendrier scolaire : fenêtres APPROXIMATIVES (les dates exactes changent chaque année,
# vérifiez le calendrier officiel du ministère de l'Éducation et ajustez si besoin).
SCHOOL_HOLIDAYS = [            # (début (mois, jour), fin (mois, jour), nom)
    ((10, 26), (11, 3), "Vacances d'automne"),
    ((12, 20), (1, 3), "Vacances d'hiver"),
    ((3, 15), (3, 31), "Vacances de printemps"),
]
EXAM_PERIODS = [
    ((6, 1), (6, 20), "Examens du baccalauréat"),
    ((6, 25), (7, 5), "Résultats du baccalauréat"),
]


def _in_window(d: date, start: tuple, end: tuple) -> bool:
    md = (d.month, d.day)
    return start <= md <= end if start <= end else (md >= start or md <= end)   # fenêtre à cheval sur l'année


def school_holiday(d: date) -> str | None:
    return next((n for s, e, n in SCHOOL_HOLIDAYS if _in_window(d, s, e)), None)


def exam_period(d: date) -> str | None:
    return next((n for s, e, n in EXAM_PERIODS if _in_window(d, s, e)), None)


def national_day(d: date) -> str | None:
    return NATIONAL_DAYS.get((d.month, d.day))


def religious_feast(d: date) -> str | None:
    """Mouled et Ras el Am el Hijri (± 1 jour). Ramadan et Aïds ont leurs propres variables."""
    if _near(d, MOULED, 1):
        return "Mouled"
    if _near(d, RAS_EL_AM_HIJRI, 1):
        return "Ras el Am el Hijri"
    return None


def is_valentine(d: date) -> bool:
    return d.month == 2 and 12 <= d.day <= 14


def is_new_year_eve(d: date) -> bool:
    return (d.month == 12 and d.day >= 28) or (d.month == 1 and d.day == 1)


def time_slot(hour: int, ramadan: bool) -> str:
    """Créneau horaire local, avec le rythme spécifique du Ramadan."""
    if ramadan:
        if 19 <= hour or hour < 2:
            return "ramadan_nuit"       # après l'iftar : feuilletons, recettes, promos
        if 15 <= hour < 19:
            return "ramadan_avant_iftar"
    if 12 <= hour < 14:
        return "pause_dejeuner"
    if 17 <= hour < 21:
        return "fin_journee"
    if 21 <= hour or hour < 1:
        return "soiree"
    if 1 <= hour < 7:
        return "nuit"
    return "journee_travail"


def calendar_features(ts: pd.Series) -> pd.DataFrame:
    """Construit toutes les variables temporelles à partir d'une série de datetimes (heure de Tunis)."""
    ts = pd.to_datetime(ts)
    d = ts.dt.date
    ram = d.map(is_ramadan)
    hour = ts.dt.hour
    out = pd.DataFrame({
        "hour": hour,
        "day_of_week": ts.dt.dayofweek,
        "month": ts.dt.month,
        "is_weekend": ts.dt.dayofweek.isin([5, 6]).astype(int),
        "is_ramadan": ram.astype(int),
        "is_aid": d.map(is_aid).astype(int),
        "is_soldes": d.map(is_soldes).astype(int),
        "is_rentree": d.map(is_rentree).astype(int),
        "is_summer": d.map(is_summer).astype(int),
        "is_school_holiday": d.map(lambda x: school_holiday(x) is not None).astype(int),
        "is_exam_period": d.map(lambda x: exam_period(x) is not None).astype(int),
        "is_national_day": d.map(lambda x: national_day(x) is not None).astype(int),
        "is_religious_feast": d.map(lambda x: religious_feast(x) is not None).astype(int),
        "is_valentine": d.map(is_valentine).astype(int),
        "is_new_year": d.map(is_new_year_eve).astype(int),
        "time_slot": [time_slot(h, r) for h, r in zip(hour, ram)],
    }, index=ts.index)
    out["is_peak_hour"] = out["time_slot"].isin(["pause_dejeuner", "fin_journee", "ramadan_nuit"]).astype(int)
    # encodage cyclique de l'heure (23h est proche de 0h)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out


def period_label(dt: datetime) -> str:
    d = dt.date() if isinstance(dt, datetime) else dt
    tags = []
    if is_ramadan(d): tags.append("Ramadan")
    if is_aid(d): tags.append("Aïd")
    if is_soldes(d): tags.append("Soldes")
    if is_rentree(d): tags.append("Rentrée")
    if is_summer(d): tags.append("Été")
    for f in (school_holiday, exam_period, national_day, religious_feast):
        if (name := f(d)):
            tags.append(name)
    if is_valentine(d): tags.append("Saint-Valentin")
    if is_new_year_eve(d) and not national_day(d): tags.append("Fêtes de fin d'année")
    return ", ".join(tags) or "Période normale"
