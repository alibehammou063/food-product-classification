import pandas as pd
import argparse
import os
from sklearn.model_selection import StratifiedGroupKFold,cross_validate
from config import REPORTS_DIR,RANDOM_STATE
from src.prepare_data import load_dataset,split_dataset,training_groups
from src.models import model_registry

def main():
    data=load_dataset(); X,_,y,_=split_dataset(data); groups=training_groups(data,X)
    cv=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=RANDOM_STATE).split(X,y,groups))
    for a,b in cv: assert not set(groups.iloc[a]) & set(groups.iloc[b])
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true",help="Resume an interrupted comparison only with unchanged data and configuration")
    args=parser.parse_args()
    output=REPORTS_DIR/"model_comparison.csv"
    results=pd.read_csv(output).to_dict("records") if args.resume and output.exists() else []
    completed={r["Model"] for r in results}
    for name,model in model_registry().items():
        if name in completed: continue
        print('Training:',name,flush=True)
        scores=cross_validate(model,X,y,cv=cv,scoring={'accuracy':'accuracy','macro_f1':'f1_macro','weighted_f1':'f1_weighted'},n_jobs=int(os.environ.get("FOOD_CV_JOBS", "3")),error_score='raise')
        results.append({'Model':name,'Accuracy':scores['test_accuracy'].mean(),'Macro F1':scores['test_macro_f1'].mean(),'Macro F1 Std':scores['test_macro_f1'].std(),'Weighted F1':scores['test_weighted_f1'].mean()})
        print(results[-1],flush=True)
        pd.DataFrame(results).sort_values('Macro F1',ascending=False).to_csv(REPORTS_DIR/'model_comparison.csv',index=False)
    print('Comparison complete',flush=True)
if __name__=='__main__': main()
