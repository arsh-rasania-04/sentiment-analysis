"""Compare paired test predictions without loading model weights."""
from pathlib import Path
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parent
labels=['negative','neutral','positive']
names=['baseline','xlmr','muril']
frames=[pd.read_csv(base/f'reports/{n}_test_predictions.csv') for n in names]
ref=frames[0]
if (base/'data/processed/test.csv').exists():
    ref=pd.read_csv(base/'data/processed/test.csv')
for f in frames:
    assert f.uid.is_unique and f[['uid','label','clean_text']].equals(ref[['uid','label','clean_text']])
    probs=f[['prob_'+l for l in labels]].to_numpy()
    assert np.allclose(probs.sum(axis=1),1,atol=1e-5)
    assert (np.array(labels)[probs.argmax(1)]==f.pred_label).all()
def ids(s):
    assert s.isin(labels).all()
    return pd.Categorical(s,categories=labels).codes
y=ids(ref.label)
def f1(mat):
    return np.mean(2*np.diagonal(mat,axis1=-2,axis2=-1)/(mat.sum(-1)+mat.sum(-2)),axis=-1)
rng=np.random.default_rng(42)
idx=rng.integers(len(y),size=(5000,len(y)),dtype=np.int32)
samples=[]
scores=[]
for name,f in zip(names,frames):
    p=ids(f.pred_label)
    key=3*y+p
    cm=np.bincount(key,minlength=9).reshape(3,3)
    print(name,len(y),f1(cm),(p==y).mean(),cm)
    scores.append(f1(cm))
    samples.append(f1(np.array([np.bincount(key[i],minlength=9) for i in idx]).reshape(-1,3,3)))
for i,j in [(1,0),(2,0),(2,1)]:
    print(names[i],'-',names[j],scores[i]-scores[j],np.quantile(samples[i]-samples[j],[.025,.975]))
