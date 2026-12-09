"""Tabular classification using imputation, scaling, PyTorch FCNN or MLP. Synthetic indicators or supplied CSV.
Run: pip install numpy pandas scikit-learn matplotlib
Then: python project.py
Optional dependencies: torch, tensorflow, statsmodels, xgboost (where applicable).
"""
from pathlib import Path
import argparse, json, hashlib, hmac, secrets, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, f1_score, roc_auc_score
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import sqlite3

SEED = 42
def rng(): return np.random.default_rng(SEED)
def regression(y,p): return {"rmse":float(np.sqrt(mean_squared_error(y,p))),"mae":float(mean_absolute_error(y,p)),"r2":float(r2_score(y,p))}
def classification(y,p,prob=None):
    result={"accuracy":float(accuracy_score(y,p)),"f1_macro":float(f1_score(y,p,average="macro"))}
    if prob is not None: result["auc"]=float(roc_auc_score(y,prob))
    return result
def plot(out, name, labels, values, ylabel):
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(labels,values,color="#367b91"); ax.set_ylabel(ylabel); ax.tick_params(axis="x",rotation=20); fig.tight_layout(); fig.savefig(out/name,dpi=150); plt.close(fig)
def write(out, result):
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result

def chronic(out,source=None):
    """High-dimensional tabular FCNN demonstration; synthetic public-health indicators."""
    r=rng()
    if source: df=pd.read_csv(source)
    else:
        X=r.normal(size=(1200,45)); y=(X[:,0]+X[:,1]-.6*X[:,2]+r.normal(0,.5,len(X))>0).astype(int); X[r.random(X.shape)<.025]=np.nan; df=pd.DataFrame(X,columns=[f"indicator_{i}" for i in range(45)]); df["label"]=y
    X=df.drop(columns="label").select_dtypes(include="number"); y=df.label
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=SEED)
    pre=make_pipeline(SimpleImputer(strategy="median"),StandardScaler()); a=pre.fit_transform(Xtr); b=pre.transform(Xte)
    try:
        import torch
        from torch import nn
        torch.manual_seed(SEED); torch.set_num_threads(1)
        labels,yi=np.unique(ytr,return_inverse=True)
        net=nn.Sequential(nn.Linear(a.shape[1],64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,len(labels)))
        opt=torch.optim.Adam(net.parameters(),lr=.001); loss=nn.CrossEntropyLoss()
        ds=torch.utils.data.TensorDataset(torch.tensor(a,dtype=torch.float32),torch.tensor(yi,dtype=torch.long))
        for _ in range(15):
            for xb,yb in torch.utils.data.DataLoader(ds,batch_size=64,shuffle=True):
                opt.zero_grad(); value=loss(net(xb),yb); value.backward(); opt.step()
        with torch.no_grad(): pred=labels[net(torch.tensor(b,dtype=torch.float32)).argmax(1).numpy()]
        backend="PyTorch FCNN"
    except ImportError:
        model=MLPClassifier(hidden_layer_sizes=(64,32),activation="tanh",max_iter=350,random_state=SEED); model.fit(a,ytr); pred=model.predict(b); backend="scikit-learn MLP fallback"
    return write(out,{"data":"CSV input" if source else "synthetic indicators, not CDC records","backend":backend,"test":classification(yte,pred)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Tabular classification using imputation, scaling, PyTorch FCNN or MLP. Synthetic indicators or supplied CSV.')
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--csv", help="Optional dataset CSV; see portfolio documentation for schema")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(chronic(output, args.csv), indent=2))
