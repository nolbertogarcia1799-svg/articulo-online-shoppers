"""Tablero académico: LightGBM, semilla 2026; datos públicos UCI."""
from pathlib import Path
import numpy as np,pandas as pd,streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix
from lightgbm import LGBMClassifier
import shap
st.set_page_config(page_title="Online Shoppers | Unidad III",layout="wide")
root=Path(__file__).resolve().parent
ARCHIVO=next((p for p in [root/'data/online_shoppers_intention.csv',root.parent/'data/raw/online_shoppers_intention.csv',root.parent/'online_shoppers_intention.csv'] if p.exists()),None)
OBJETIVO='Revenue'; EXCLUIR=['PageValues']; TITULO='Predicción de conversiones en comercio electrónico'
st.title(TITULO)
st.caption('Nolberto Garcia Valdez · UPeU · Uso académico, no validado para decisiones comerciales')
if ARCHIVO is None:
 st.error('Falta la base original UCI en data.');st.stop()
@st.cache_resource
def fit(path):
 d=pd.read_csv(path);y=d[OBJETIVO].astype(int);X=d.drop(columns=[OBJETIVO]+EXCLUIR)
 cat=['Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend'];num=[c for c in X if c not in cat]
 for c in cat:X[c]=X[c].astype(str)
 tr,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=2026)
 prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)],sparse_threshold=0)
 pipe=Pipeline([('prep',prep),('model',LGBMClassifier(n_estimators=150,num_leaves=15,learning_rate=.05,min_child_samples=25,verbosity=-1,n_jobs=2,random_state=2026))]).fit(X.iloc[tr],y.iloc[tr])
 return X.iloc[te],y.iloc[te],pipe,num,cat
X,y,pipe,num,cat=fit(str(ARCHIVO));p=pipe.predict_proba(X)[:,1]
@st.cache_data
def global_shap(path):
 X,y,pipe,num,cat=fit(path);pre=pipe.named_steps['prep'];model=pipe.named_steps['model'];z=pre.transform(X);ex=shap.TreeExplainer(model)(z)
 labels=num+[f'{c}={v}' for c,vs in zip(cat,pre.named_transformers_['cat'].categories_) for v in vs]
 g=pd.DataFrame({c:ex.values[:,[i for i,n in enumerate(labels) if n==c or n.startswith(c+'=')]].sum(1) for c in X.columns})
 return g.abs().mean().sort_values(ascending=False),g
threshold=st.sidebar.slider('Umbral de clasificación',0.01,0.99,0.09,0.01)
st.sidebar.caption('0,09: elegido por F2 en validación cruzada. Cambios en este tablero son exploratorios, no una nueva selección del umbral.')
tn,fp,fn,tp=confusion_matrix(y,p>=threshold,labels=[0,1]).ravel()
a,b,c,d=st.columns(4);a.metric('AUC-ROC',f'{roc_auc_score(y,p):.3f}');b.metric('AP',f'{average_precision_score(y,p):.3f}');c.metric('Sensibilidad',f'{tp/(tp+fn):.1%}');d.metric('Falsas alarmas',int(fp))
st.subheader('Matriz de confusión: prueba reservada')
st.dataframe(pd.DataFrame([[tn,fp],[fn,tp]],index=['Sin compra real','Compra real'],columns=['Predice no','Predice sí']))
importance,g=global_shap(str(ARCHIVO))
st.subheader('Variables más influyentes (SHAP agrupado)')
st.bar_chart(importance.head(10));st.caption('Media de contribuciones absolutas en log-odds. No establece causalidad.')
st.subheader('Explorar una sesión de prueba')
default=int(np.flatnonzero(X.index==8317)[0]) if 8317 in X.index else 0
i=st.number_input('Posición de la sesión',0,len(X)-1,default,1)
row=X.iloc[[i]].copy();st.write(f'Resultado observado: {"compra" if y.iloc[i] else "sin compra"}. Predicción original: {p[i]:.2%}.')
st.bar_chart(g.iloc[i].sort_values(key=abs,ascending=False).head(8))
with st.expander('Simular cambios en esta sesión'):
 for col in ['ExitRates','BounceRates','ProductRelated_Duration']:
  row[col]=st.number_input(col,min_value=0.,max_value=(1. if col.endswith('Rates') else 100000.),value=float(row[col].iloc[0]),format='%.5f')
 if float(row.BounceRates.iloc[0])>float(row.ExitRates.iloc[0]):st.warning('Escenario incoherente: rebote supera salida.')
 else:
  v=pipe.predict_proba(row)[0,1];st.metric('Probabilidad del escenario',f'{v:.2%}');st.write('Clasificación: '+('compra' if v>=threshold else 'sin compra'))
st.caption('Fuente: Sakar y Kastro (2018), UCI, CC BY 4.0. https://doi.org/10.24432/C5F88Q')
