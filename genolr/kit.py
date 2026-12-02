"""
Fragment-size lookup for the degradation model.

Supply a CSV with columns  Marker, Allele, Size  (bp) for the kit used, e.g.
exported from the kit's bin set.  Sizes of alleles not listed are obtained by
linear interpolation/extrapolation on the allele number within the marker.
Without a kit file the degradation option is unavailable (a degradation slope
without real fragment sizes would be meaningless).
"""
from __future__ import annotations

import csv
from typing import Dict, Optional

import numpy as np

from .data import canonical_marker, format_allele, allele_numeric


class KitSizes:
    def __init__(self, table: Dict[str, Dict[str, float]], name: str = ""):
        self.table = table
        self.name = name
        self._fit = {}
        for m, d in table.items():
            xs = [(allele_numeric(a), s) for a, s in d.items() if allele_numeric(a) is not None]
            if len(xs) >= 2:
                x = np.array([v for v, _ in xs]); y = np.array([s for _, s in xs])
                self._fit[m] = np.polyfit(x, y, 1)
            elif len(xs) == 1:
                self._fit[m] = np.array([4.0, xs[0][1] - 4.0 * xs[0][0]])

    def __call__(self, marker_key: str, allele: str) -> Optional[float]:
        d = self.table.get(marker_key)
        if d and allele in d:
            return d[allele]
        v = allele_numeric(allele)
        if marker_key in self._fit and v is not None:
            a, b = self._fit[marker_key]
            return float(a * v + b)
        return None

    @staticmethod
    def from_csv(path: str) -> "KitSizes":
        t: Dict[str, Dict[str, float]] = {}
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                r = {k.strip().lower(): v for k, v in r.items()}
                m = canonical_marker(r.get("marker", ""))
                a = format_allele(r.get("allele", ""))
                s = r.get("size", "")
                if m and a and s:
                    t.setdefault(m, {})[a] = float(s)
        return KitSizes(t, name=path)
