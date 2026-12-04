
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import numpy as np
from gate import load_unit, train_val_split
f,s=load_unit("MSL"); fit,_=train_val_split(f.iloc[:s].drop(columns="label"),0.8,None); v=fit.values.astype(float)
u=[len(np.unique(v[:,c])) for c in range(v.shape[1])]; print("unique ch0",u[0],"others max",max(u[1:]))
x=v[:,0]; print("ch0 std",x.std(),"range",x.min(),x.max())
B=v[:,1:]; act=(B.std(0)>0); print("binary channels that ever change in train:",int(act.sum()))
flip=np.abs(np.diff(B,axis=0)).sum(1)>0; dx=np.abs(np.diff(x))
print("mean |dch0| at command flips",dx[flip].mean() if flip.any() else None,"elsewhere",dx[~flip].mean(), "flip steps",int(flip.sum()))
from numpy.linalg import lstsq
X=np.c_[B[:,act],np.ones(len(B))]; coef,res,_,_=lstsq(X,x,rcond=None); r2=1-((x-X@coef)**2).sum()/((x-x.mean())**2).sum(); print("R2 ch0 ~ binary(same time)",r2)
