"""Explicit feature allowlist; group identical nonempty text before splitting."""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from config import DATA_PATH,TARGET_COLUMN,RANDOM_STATE,TEXT_COLUMNS,NUMERIC_COLUMNS,MISSING_COLUMNS,CATEGORY_COLUMNS
from src.features import combine_text_features
FEATURE_COLUMNS = NUMERIC_COLUMNS + MISSING_COLUMNS + ['combined_text'] + CATEGORY_COLUMNS

def load_dataset():
    data = pd.read_csv(DATA_PATH,low_memory=False,dtype={'code':'string'})
    missing = set([TARGET_COLUMN]+TEXT_COLUMNS+NUMERIC_COLUMNS+MISSING_COLUMNS+CATEGORY_COLUMNS)-set(data.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    data = data.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    data['combined_text'] = combine_text_features(data)
    data['countries_tags'] = data['countries_tags'].fillna('').astype(str)
    data['group'] = ['text:'+t if t else f'empty:{i}' for i,t in enumerate(data['combined_text'])]
    return data

def split_dataset(data):
    X,y = data[FEATURE_COLUMNS],data[TARGET_COLUMN]
    train,test = next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE).split(X,y,data['group']))
    assert not set(data.iloc[train]['group']) & set(data.iloc[test]['group'])
    return X.iloc[train],X.iloc[test],y.iloc[train],y.iloc[test]

def training_groups(data,X): return data.loc[X.index,'group']

if __name__=='__main__':
    a,b,_,_=split_dataset(load_dataset()); print(f'{len(a)} training / {len(b)} testing, no shared text groups')
