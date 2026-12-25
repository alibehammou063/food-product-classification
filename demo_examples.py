"""Non-interactive smoke examples. Examples are not a benchmark."""
import json
import joblib
import pandas as pd
from config import MODEL_DIR, NUMERIC_COLUMNS
from src.validation import validate_measurements, add_indicators
from src.features import combine_text_features
from src.prepare_data import FEATURE_COLUMNS

def main():
    examples=[
        {'product_name':'Plain Greek yogurt','ingredients_text':'Milk, cream, milk proteins, yogurt cultures','energy_kcal_100g':97,'fat_100g':5,'saturated-fat_100g':3.3,'carbohydrates_100g':3.6,'sugars_100g':3.2,'fiber_100g':0,'proteins_100g':9,'salt_100g':0.1,'sodium_100g':0.04,'countries_tags':''},
        {'product_name':'Jus de pomme','ingredients_text':'Pur jus de pomme','energy_kcal_100g':46,'carbohydrates_100g':11,'sugars_100g':10,'fat_100g':0,'proteins_100g':0.1,'countries_tags':''},
        {'product_name':'Pasta di semola di grano duro','ingredients_text':'Semola di grano duro, acqua','energy_kcal_100g':350,'carbohydrates_100g':72,'proteins_100g':12,'countries_tags':''},
    ]
    df=pd.DataFrame(examples).reindex(columns=['product_name','ingredients_text']+NUMERIC_COLUMNS+['countries_tags']); df,_=validate_measurements(df); df=add_indicators(df); df['combined_text']=combine_text_features(df)
    model=joblib.load(MODEL_DIR/'food_classifier.joblib'); probs=model.predict_proba(df[FEATURE_COLUMNS]); pred=model.predict(df[FEATURE_COLUMNS]); results=[]
    for name,category,pr in zip(df.product_name,pred,probs):
        ranking=sorted(zip(model.classes_,pr),key=lambda x:x[1],reverse=True)[:3]
        results.append({'product':name,'predicted_category':category,'top3':[{ 'category':c,'estimated_probability':float(p)} for c,p in ranking]})
    print(json.dumps(results,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
