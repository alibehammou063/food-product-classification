"""Shared deterministic training and prediction validation."""
import numpy as np
import pandas as pd
from config import NUMERIC_COLUMNS

def validate_measurements(frame):
    frame = frame.copy()
    audit = []
    for col in NUMERIC_COLUMNS:
        if col not in frame: continue
        v = pd.to_numeric(frame[col], errors='coerce')
        limit = 900 if col == 'energy_kcal_100g' else 100
        bad = v.notna() & (~np.isfinite(v) | (v < 0) | (v > limit))
        audit.append({'check': col + ': outside physical bounds', 'flagged': int(bad.sum())})
        frame[col] = v.mask(bad)
    for child,parent in [('saturated-fat_100g','fat_100g'),('sugars_100g','carbohydrates_100g')]:
        if child in frame and parent in frame:
            bad = frame[child] > frame[parent] + 0.1
            audit.append({'check': child + ' > ' + parent + ' + 0.1', 'flagged': int(bad.sum())})
            frame.loc[bad,[child,parent]] = np.nan
    return frame,pd.DataFrame(audit)

def add_indicators(frame):
    frame = frame.copy()
    for col in NUMERIC_COLUMNS:
        if col in frame: frame[col+'_missing'] = frame[col].isna().astype('int8')
    return frame
