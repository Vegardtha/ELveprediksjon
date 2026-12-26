"""Liknende døgn i prognosearkivet, så historiske døgn kan få ekte prognosefeil.

Arkivet starter i mars 2024, så før det kjenner vi bare været som kom. En modell som trenes på det, lærer at
værmeldingen alltid stemmer, og blir for skråsikker på dag 4–9. Når nettet trenes (lstm.History.rows), får hvert
historisk døgn derfor feilene fra et liknende døgn i arkivet: samme stasjon, omtrent like mye regn de neste ni døgnene
og helst samme årstid. Feilene flyttes samlet for hele perioden, så sammenhengen mellom dagene (for tidlig, for vått,
bommet helt) blir med.
"""
import numpy as np
import pandas as pd

LEADS = range(2, 11)  # GTS-døgn t+2..t+10; t+1 er alltid observert
NEAREST = 8  # trekk tilfeldig blant så mange liknende døgn
MIN_LIBRARY = 60  # færre arkivdøgn enn dette gir ingen brukbar likhet
CEILING = 1.2  # største kunstige døgnnedbør, i forhold til den største stasjonen har hatt
_WEIGHT = np.array([1, 1, 1, 1, 0.8, 0.7, 0.6, 0.5, 0.5])  # likhet de første døgnene betyr mest
_SEASON = 0.3


def nearest(df: pd.DataFrame, library: np.ndarray) -> np.ndarray:
    """(rader, NEAREST): for hver rad i `df` radnumrene i `library` som likner mest. Et døgn likner aldri på seg selv."""
    rain = np.column_stack([df["rr"].shift(-k).to_numpy(float) for k in LEADS])
    a = 2 * np.pi * df.index.day_of_year.to_numpy() / 365.25
    X = np.column_stack([np.log1p(np.nan_to_num(rain)) * _WEIGHT, _SEASON * np.sin(a), _SEASON * np.cos(a)]).astype("float32")
    Z = X[library]
    d = (X ** 2).sum(axis=1)[:, None] + (Z ** 2).sum(axis=1)[None] - 2 * X @ Z.T
    d[library, np.arange(len(library))] = np.inf
    return library[np.argpartition(d, NEAREST, axis=1)[:, :NEAREST]]
