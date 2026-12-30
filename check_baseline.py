"""Refit the logged winning baseline after python -m src.prepare_data."""
from src.baseline import build_baseline_pipeline
from sklearn.metrics import f1_score
import pandas as pd
from pathlib import Path
base=Path(__file__).resolve().parent
train,test=[pd.read_csv(base/f'data/processed/{k}.csv') for k in ['train','test']]
clf=build_baseline_pipeline(word_ngram_range=(1,3),char_ngram_range=(3,5),c_value=.5)
clf.fit(train.clean_text.fillna(''),train.label)
pred=clf.predict(test.clean_text.fillna(''))
ref=pd.read_csv(base/'reports/baseline_test_predictions.csv')
assert test.uid.equals(ref.uid)
print('Macro F1',f1_score(test.label,pred,average='macro'),'changed predictions',sum(pred!=ref.pred_label))
