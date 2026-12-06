from pathlib import Path
import os, sys, json, warnings, itertools, importlib.metadata as im
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import numpy as np,pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_predict,cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder,OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix,fbeta_score,brier_score_loss
from sklearn.base import clone
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import shap
from lime.lime_tabular import LimeTabularExplainer
warnings.filterwarnings('ignore')
root=Path(__file__).resolve().parent
data=root/'online_shoppers_intention.csv'
if not data.exists(): data=root/'data/raw/online_shoppers_intention.csv'
out=root/'results_u3';out.mkdir(exist_ok=True)
seed=2026
d=pd.read_csv(data);y=d.Revenue.astype(int);X=d.drop(columns=['Revenue','PageValues'])
cat=['Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend'];num=[c for c in X if c not in cat]
for c in cat:X[c]=X[c].astype(str)
prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)],sparse_threshold=0)
itr,ite=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
Xt,Xs=X.iloc[itr],X.iloc[ite];yt,ys=y.iloc[itr],y.iloc[ite]
cv=StratifiedKFold(5,shuffle=True,random_state=seed)
models={'Elastic Net':LogisticRegression(solver='saga',penalty='elasticnet',l1_ratio=.5,C=1,max_iter=350,tol=.002,random_state=seed),'Random Forest':RandomForestClassifier(n_estimators=120,min_samples_leaf=2,n_jobs=2,random_state=seed),'XGBoost':XGBClassifier(n_estimators=140,max_depth=3,learning_rate=.06,subsample=.85,colsample_bytree=.9,eval_metric='logloss',n_jobs=2,random_state=seed),'LightGBM':LGBMClassifier(n_estimators=150,num_leaves=15,learning_rate=.05,min_child_samples=25,verbosity=-1,n_jobs=2,random_state=seed)}
def metrics(y,p,t):
 tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel()
 return dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),threshold=t,tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),precision=tp/max(1,tp+fp),f2=fbeta_score(y,p>=t,beta=2),brier=brier_score_loss(y,p))
def intervals(y,p,t):
 rng=np.random.default_rng(seed); y=np.asarray(y);p=np.asarray(p); pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
 vals=[]
 for _ in range(1000):
  i=np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]
  vals.append([roc_auc_score(y[i],p[i]),average_precision_score(y[i],p[i]),np.mean(p[i][y[i]==1]>=t)])
 return dict(zip(['auc','ap','sensitivity'],np.quantile(vals,[.025,.975],axis=0).T.tolist()))
res={};pipes={};oofs={}
for name,m in models.items():
 pipe=Pipeline([('prep',clone(prep)),('model',m)])
 oof=np.zeros(len(yt));fold=[]
 for a,b in cv.split(Xt,yt):
  est=clone(pipe).fit(Xt.iloc[a],yt.iloc[a]);pr=est.predict_proba(Xt.iloc[b])[:,1];oof[b]=pr;fold.append([roc_auc_score(yt.iloc[b],pr),average_precision_score(yt.iloc[b],pr)])
 f=np.asarray(fold);pipe.fit(Xt,yt);p=pipe.predict_proba(Xs)[:,1]
 t=float(max(np.arange(.01,1,.01),key=lambda t:fbeta_score(yt,oof>=t,beta=2)))
 res[name]=dict(cv_auc=f[:,0].mean(),cv_auc_sd=f[:,0].std(ddof=1),cv_ap=f[:,1].mean(),cv_ap_sd=f[:,1].std(ddof=1),standard=metrics(ys,p,.5),adjusted=metrics(ys,p,t),ci=intervals(ys,p,t),oof_f2=fbeta_score(yt,oof>=t,beta=2))
 pipes[name]=pipe;oofs[name]=oof;print(name,res[name],flush=True)
# Selected in Unit II; no selection with test data in this analysis.
name='LightGBM';pipe=pipes[name];t=res[name]['adjusted']['threshold'];p=pipe.predict_proba(Xs)[:,1]
pre=pipe.named_steps['prep'];model=pipe.named_steps['model'];z=pre.transform(Xs)
enc=pre.named_transformers_['cat'];labels=num+[f'{c}={v}' for c,vs in zip(cat,enc.categories_) for v in vs]
ex=shap.TreeExplainer(model);sv=ex(z);values=np.asarray(sv.values);base=np.asarray(sv.base_values)
assert values.shape==z.shape
assert np.max(np.abs(base+values.sum(1)-model.predict(z,raw_score=True)))<1e-5
# original variable groups, aggregate signed contributions of one-hot columns before taking abs
groups={c:[i for i,n in enumerate(labels) if n==c or n.startswith(c+'=')] for c in X.columns}
g=pd.DataFrame({c:values[:,ix].sum(1) for c,ix in groups.items()})
order=g.abs().mean().sort_values(ascending=False)
dirs={}
for c in order.index:
 if c in num:
  q=Xs[c].quantile([.25,.75]); lo=g.loc[Xs[c].to_numpy()<=q.iloc[0],c].mean();hi=g.loc[Xs[c].to_numpy()>=q.iloc[1],c].mean();dirs[c]={'low':float(lo),'high':float(hi),'q25':float(q.iloc[0]),'q75':float(q.iloc[1])}
 else:dirs[c]={str(v):float(g.loc[Xs[c].to_numpy()==v,c].mean()) for v in Xs[c].unique()}
# plot aggregate global and standardized beeswarm for numerical vars
plt.figure(figsize=(8,4.8));order.head(12).sort_values().plot.barh(color='#27658a');plt.xlabel('Media de |SHAP agrupado| (log-odds)');plt.tight_layout();plt.savefig(out/'shap_global.png',dpi=220);plt.close()
# SHAP summary: numeric value percentile in color; categorical inputs in gray.
fig,ax=plt.subplots(figsize=(8.8,5.4));rng=np.random.default_rng(seed)
top=list(order.head(10).index)
for j,c in enumerate(reversed(top)):
 yy=j+rng.uniform(-.23,.23,len(g)); x=g[c].to_numpy()
 if c in num:
  colors=Xs[c].rank(pct=True).to_numpy()
  sc=ax.scatter(x,yy,c=colors,cmap='coolwarm',vmin=0,vmax=1,s=7,alpha=.32,linewidths=0)
 else:ax.scatter(x,yy,c='#696969',s=7,alpha=.30,linewidths=0)
ax.axvline(0,color='#555555',lw=.8);ax.set_yticks(range(len(top)),list(reversed(top)));ax.set_xlabel('SHAP agrupado (log-odds de compra)')
cb=fig.colorbar(sc,ax=ax,pad=.02);cb.set_label('Percentil del valor numérico');cb.set_ticks([0,1],labels=['Bajo','Alto'])
fig.tight_layout();fig.savefig(out/'shap_summary.png',dpi=220);plt.close(fig)
# pick false negative near threshold, using explicit deterministic rule
candidates=np.flatnonzero((ys.to_numpy()==1)&(p<t));i=int(candidates[np.argmax(p[candidates])]);case=Xs.iloc[[i]].copy();prob=float(p[i])
# LIME in original feature space ordinal encoding categories; train-only distribution
ordenc=OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1).fit(Xt[cat])
def encode(x):return np.column_stack([x[num].to_numpy(float),ordenc.transform(x[cat])])
def predict(arr):
 df=pd.DataFrame(arr[:,:len(num)],columns=num)
 codes=np.clip(np.rint(arr[:,len(num):]).astype(int),0,np.array([len(v)-1 for v in ordenc.categories_]))
 df[cat]=ordenc.inverse_transform(codes)
 return pipe.predict_proba(df[X.columns])
lime=LimeTabularExplainer(encode(Xt),feature_names=num+cat,class_names=['Sin compra','Compra'],categorical_features=list(range(len(num),len(num)+len(cat))),categorical_names={len(num)+k:list(v) for k,v in enumerate(ordenc.categories_)},random_state=seed,discretize_continuous=True)
e=lime.explain_instance(encode(case)[0],predict,labels=(1,),num_features=10,num_samples=5000)
local=e.as_list(label=1)
# counterfactual: only observed feasible joint navigation blocks from training buyers; preserve calendar and visit context. Replace top 1-3 numerical features using observed quantiles from train buyers; rates must bounce<=exit and durations >=0, all counts unchanged.
mutable=[c for c in order.index if c in ['BounceRates','ExitRates','ProductRelated_Duration','Administrative_Duration','Informational_Duration'] and (not c.endswith('_Duration') or float(case.iloc[0][c.replace('_Duration','')])>0)]
opts={c:sorted(set(float(v) for v in Xt.loc[yt==1,c].quantile([.1,.25,.5,.75,.9]))) for c in mutable}
cand=[]
for k in range(1,min(3,len(mutable))+1):
 for cols in itertools.combinations(mutable,k):
  for v in itertools.product(*(opts[c] for c in cols)):
   row=case.iloc[0].copy()
   for c,a in zip(cols,v):row[c]=a
   if row.BounceRates>row.ExitRates:continue
   if all(float(row[c])==float(case.iloc[0][c]) for c in cols):continue
   dist=sum(abs(float(row[c])-float(case.iloc[0][c]))/max(float(Xt[c].quantile(.75)-Xt[c].quantile(.25)),1e-8) for c in cols)
   cand.append((k,dist,cols,row))
 if cand:
  pp=pipe.predict_proba(pd.DataFrame([a[3] for a in cand]))[:,1]
  good=[(a,float(v)) for a,v in zip(cand,pp) if v>=t]
  if good:break
else:good=[]
cf=None
if good:
 a,cp=min(good,key=lambda x:(x[0][0],x[0][1],-x[1]));cf={'prob':cp,'changes':{c:[float(case.iloc[0][c]),float(a[3][c])] for c in a[2]}}
# standard waterfall on transformed features; group at source variable instead
shap.plots.waterfall(shap.Explanation(values=g.iloc[i].to_numpy(),base_values=float(base[i]),data=case.iloc[0].to_numpy(),feature_names=list(g.columns)),max_display=12,show=False)
plt.gcf().set_size_inches(9,6);plt.tight_layout();plt.savefig(out/'shap_case.png',dpi=220,bbox_inches='tight');plt.close()
# disaggregated by visitor type
sub={}
for v in Xs.VisitorType.unique():
 j=Xs.VisitorType.to_numpy()==v
 sub[v]={'n':int(j.sum()),'positive':int(ys.to_numpy()[j].sum()),'metrics':metrics(ys.to_numpy()[j],p[j],t) if len(np.unique(ys.to_numpy()[j]))==2 else None}
results={'n':len(d),'train':len(yt),'test':len(ys),'train_pos':int(yt.sum()),'test_pos':int(ys.sum()),'models':res,'importance':order.to_dict(),'directions':dirs,'case':{'index':int(ite[i]),'actual':int(ys.iloc[i]),'prob':prob,'base':float(base[i]),'raw_score':float(base[i]+values[i].sum()),'features':case.iloc[0].to_dict(),'shap':g.iloc[i].sort_values(key=abs,ascending=False).to_dict(),'lime':local,'lime_r2':float(e.score),'lime_pred':float(e.local_pred[0]),'counterfactual':cf},'subgroups':sub,'versions':{k:im.version(k) for k in ['numpy','pandas','scikit-learn','lightgbm','xgboost-cpu','shap','lime','matplotlib']},'python':sys.version.split()[0]}
(out/'results.json').write_text(json.dumps(results,indent=2,default=str))
print('FINISHED',flush=True)
