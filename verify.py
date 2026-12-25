"""Quick deterministic checks for the revised preprocessing and split."""
import unittest
import pandas as pd
from src.validation import validate_measurements, add_indicators
from src.prepare_data import load_dataset, split_dataset, FEATURE_COLUMNS
from src.features import normalize_text

class Checks(unittest.TestCase):
    def test_validation(self):
        frame=pd.DataFrame({'sodium_100g':[37000.0,0.1], 'fat_100g':[1.,5.], 'saturated-fat_100g':[2.,3.], 'energy_kcal_100g':[float('inf'),97.]})
        clean,audit=validate_measurements(frame); clean=add_indicators(clean)
        self.assertTrue(pd.isna(clean.loc[0,'sodium_100g']))
        self.assertTrue(pd.isna(clean.loc[0,'fat_100g']))
        self.assertTrue(pd.isna(clean.loc[0,'energy_kcal_100g']))
        self.assertEqual(clean.loc[0,'sodium_100g_missing'],1)
        self.assertEqual(clean.loc[1,'energy_kcal_100g'],97.)
    def test_multilingual(self):
        self.assertEqual(normalize_text('  CRÈME   fraîche '),'crème fraîche')
        self.assertEqual(normalize_text('حليب'),'حليب')
    def test_split(self):
        d=load_dataset(); a,b,ya,yb=split_dataset(d)
        self.assertFalse(set(d.loc[a.index,'group']) & set(d.loc[b.index,'group']))
        self.assertEqual(len(a)+len(b),len(d)); self.assertEqual(set(ya),set(yb))
        self.assertFalse(set(['categories','categories_tags','food_category','code','group']) & set(FEATURE_COLUMNS))
if __name__=='__main__': unittest.main(verbosity=2)
