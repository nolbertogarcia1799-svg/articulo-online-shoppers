import os, gc
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import numpy as np,pandas as pd,torch, json, warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix,fbeta_score
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from pathlib import Path
warnings.filterwarnings('ignore')
SEED=2026;np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(2)
root=Path(__file__).resolve().parent; data=root/'online_shoppers_intention.csv'
if not data.exists():data=root/'data/raw/online_shoppers_intention.csv'
out=root/'results_u3';out.mkdir(exist_ok=True)
d=pd.read_csv(data);y=d.Revenue.astype(int);X=d.drop(columns=['Revenue','PageValues'])
cat=['Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend'];num=[c for c in X if c not in cat]
for c in cat:X[c]=X[c].astype(str)
prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)],sparse_threshold=0)
itr,ite=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=SEED)
Xt,Xs=X.iloc[itr],X.iloc[ite];yt,ys=y.iloc[itr],y.iloc[ite]
def construir(dim,hidden,dropout):
 layers=[]
 for h in hidden:
  layers.extend([nn.Linear(dim,h),nn.ReLU()])
  if dropout:layers.append(nn.Dropout(dropout))
  dim=h
 layers.append(nn.Linear(dim,1))
 return nn.Sequential(*layers)
def ajustar(x,y,v,z,hidden,dropout,lr,epocas=85,paciencia=10,regular=True):
 torch.manual_seed(SEED)
 red=construir(x.shape[1],hidden,dropout);loss=nn.BCEWithLogitsLoss()
 opt=torch.optim.Adam(red.parameters(),lr=lr,weight_decay=.0001 if regular else 0)
 ds=TensorDataset(torch.tensor(x),torch.tensor(np.array(y,dtype=np.float32)).reshape(-1,1))
 loader=DataLoader(ds,batch_size=1024,shuffle=True,generator=torch.Generator().manual_seed(SEED))
 xv=torch.tensor(v);xt=torch.tensor(x);yv=torch.tensor(np.array(z,dtype=np.float32)).reshape(-1,1);yt0=torch.tensor(np.array(y,dtype=np.float32)).reshape(-1,1)
 hist=[];best=-1;bestepoch=0;state=None;sinmejora=0
 for epoch in range(epocas):
  red.train()
  for a,b in loader:
   opt.zero_grad();l=loss(red(a),b);l.backward();opt.step()
  red.eval()
  with torch.no_grad():
   trainloss=loss(red(xt),yt0).item();valloss=loss(red(xv),yv).item();pr=torch.sigmoid(red(xv)).ravel().numpy();auc=roc_auc_score(z,pr)
  hist.append((epoch+1,trainloss,valloss,auc))
  if auc>best+1e-5:
   best=auc;bestepoch=epoch+1;state={k:t.detach().clone() for k,t in red.state_dict().items()};sinmejora=0
  else:sinmejora+=1
  if regular and sinmejora>=paciencia:break
 if regular:red.load_state_dict(state)
 return red,pd.DataFrame(hist,columns=['epoca','train_loss','val_loss','val_auc']),best,bestepoch
def train_select(X0,y0,large=False):
 a,b=train_test_split(np.arange(len(y0)),test_size=.2,stratify=y0,random_state=SEED)
 p=clone(prep).fit(X0.iloc[a]);xx=p.transform(X0.iloc[a]).astype('float32');vv=p.transform(X0.iloc[b]).astype('float32')
 configs=[('8',[8],.15,.001),('16',[16],.25,.001),('32-16',[32,16],.3,.001),('64-32',[64,32],.4,.0007)]
 rs=[]
 for nom,h,dr,lr in configs:
  m,hi,au,ep=ajustar(xx,y0.iloc[a],vv,y0.iloc[b],h,dr,lr)
  rs.append((nom,m,hi,au,ep))
 chosen=next(r for r in rs if r[3]>=max(q[3] for q in rs)-.005)
 big=ajustar(xx,y0.iloc[a],vv,y0.iloc[b],[128,64],0,.003,epocas=40,regular=False) if large else None
 return p,chosen,rs,big
def prob(p,m,X):
 m.eval()
 with torch.no_grad():return torch.sigmoid(m(torch.tensor(p.transform(X).astype('float32')))).ravel().numpy()
cv=StratifiedKFold(5,shuffle=True,random_state=SEED);oof=np.zeros(len(yt));fold=[]
for a,b in cv.split(Xt,yt):
 p,ch,_,_=train_select(Xt.iloc[a],yt.iloc[a]);pr=prob(p,ch[1],Xt.iloc[b]);oof[b]=pr;fold.append([roc_auc_score(yt.iloc[b],pr),average_precision_score(yt.iloc[b],pr)]);print('fold',len(fold),ch[0],flush=True);del p,ch,_,pr;gc.collect()
p,ch,rs,big=train_select(Xt,yt,True);pr=prob(p,ch[1],Xs);t=float(max(np.arange(.01,1,.01),key=lambda x:fbeta_score(yt,oof>=x,beta=2)))
def met(pr,t):
 tn,fp,fn,tp=confusion_matrix(ys,pr>=t).ravel()
 return {'auc':roc_auc_score(ys,pr),'ap':average_precision_score(ys,pr),'threshold':t,'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'sensitivity':tp/(tp+fn)}
f=np.asarray(fold);hg=big[1];hi=ch[2]
fig,ax=plt.subplots(1,2,figsize=(10,4.2),sharey=True)
for a,h,title in zip(ax,[hg,hi],['Red sin regularización','Red seleccionada']):
 a.plot(h.epoca,h.train_loss,label='Entrenamiento');a.plot(h.epoca,h.val_loss,label='Validación');a.set_title(title);a.set_xlabel('Época');a.legend()
ax[0].set_ylabel('Pérdida BCE');fig.tight_layout();fig.savefig(out/'neural_loss.png',dpi=220);plt.close(fig)
rng=np.random.default_rng(SEED);yy=ys.to_numpy();pos=np.flatnonzero(yy==1);neg=np.flatnonzero(yy==0);vals=[]
for _ in range(1000):
 ix=np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))];vals.append([roc_auc_score(yy[ix],pr[ix]),average_precision_score(yy[ix],pr[ix]),np.mean(pr[ix][yy[ix]==1]>=t)])
r={'cv_auc':f[:,0].mean(),'cv_auc_sd':f[:,0].std(ddof=1),'cv_ap':f[:,1].mean(),'cv_ap_sd':f[:,1].std(ddof=1),'standard':met(pr,.5),'adjusted':met(pr,t),'ci':dict(zip(['auc','ap','sensitivity'],np.quantile(vals,[.025,.975],axis=0).T.tolist())),'selected':ch[0],'val_auc':ch[3],'best_epoch':ch[4],'configs':[{'name':r[0],'val_auc':r[3],'best_epoch':r[4]} for r in rs],'large_min_loss_epoch':int(hg.loc[hg.val_loss.idxmin(),'epoca']),'large_loss_min':float(hg.val_loss.min()),'large_loss_end':float(hg.val_loss.iloc[-1]),'large_train_end':float(hg.train_loss.iloc[-1]),'regular_min_loss_epoch':int(hi.loc[hi.val_loss.idxmin(),'epoca']),'large_test':met(prob(p,big[0],Xs),.5),'torch':torch.__version__}
(out/'neural.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
