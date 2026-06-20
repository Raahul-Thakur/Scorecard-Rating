import numpy as np
from .config import PD_BANDS, SCORE_MIN, SCORE_MAX, PDO, BASE_SCORE, BASE_ODDS

def pd_to_rating(pd_value: float) -> str:
    for lo, hi, name in PD_BANDS:
        if lo <= pd_value < hi:
            return name
    return PD_BANDS[-1][2]

def proba_to_score(pd_value: float) -> float:
    """
    Convert PD to Score using odds scaling:
      odds = (1-PD)/PD
      score = BASE_SCORE + (PDO / ln(2)) * ln(odds / BASE_ODDS)
    """
    pd_value = float(np.clip(pd_value, 1e-6, 1 - 1e-6))
    odds = (1 - pd_value) / pd_value
    factor = PDO / np.log(2)
    score = BASE_SCORE + factor * np.log(odds / BASE_ODDS)
    return float(np.clip(score, SCORE_MIN, SCORE_MAX))
