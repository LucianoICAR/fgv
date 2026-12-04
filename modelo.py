import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

CAMPOS = {
 'prazo_dias': ('Prazo planejado (dias)', 1, 180),
 'custo_reais': ('Custo planejado (R$)', 100, 10000000),
 'complexidade': ('Complexidade (1–5)', 1, 5),
 'experiencia_anos': ('Experiência da equipe (anos)', 0, 40),
 'recursos_pct': ('Disponibilidade de recursos (%)', 0, 100),
 'dependencias': ('Quantidade de predecessoras', 0, 20),
 'fornecedor_pct': ('Histórico de pontualidade do fornecedor (%)', 0, 100),
 'maturidade': ('Maturidade dos requisitos (1–5)', 1, 5),
}
XCOL = list(CAMPOS)
ALVO = 'atrasou'

def validar(df, treino=False):
    df = df.copy()
    obrig = ['id','pacote'] + XCOL + ([ALVO] if treino else [])
    faltam = [c for c in obrig if c not in df]
    if faltam: raise ValueError('Colunas ausentes: '+', '.join(faltam))
    if df.empty or df[obrig].isna().any().any(): raise ValueError('Base vazia ou com valores ausentes.')
    if df.id.astype(str).duplicated().any(): raise ValueError('IDs duplicados.')
    for c, (_, minimo, maximo) in CAMPOS.items():
        df[c] = pd.to_numeric(df[c], errors='raise')
        if not df[c].between(minimo,maximo).all(): raise ValueError(f'{c}: valores fora do intervalo {minimo}–{maximo}.')
        if c in ['complexidade','maturidade','dependencias'] and not (df[c]%1==0).all(): raise ValueError(f'{c}: use inteiros.')
    if treino:
        df[ALVO]=pd.to_numeric(df[ALVO],errors='raise')
        if set(df[ALVO]) != {0,1} or df[ALVO].value_counts().min()<10 or len(df)<50: raise ValueError('Use pelo menos 50 registros e 10 exemplos de cada classe (0 e 1).')
    return df

def treinar(df, arvores=200, profundidade=8, teste=.25):
    df=validar(df,True)
    xtr,xt,ytr,yt=train_test_split(df[XCOL],df[ALVO],test_size=teste,random_state=42,stratify=df[ALVO])
    m=RandomForestClassifier(n_estimators=arvores,max_depth=profundidade, min_samples_leaf=4,random_state=42,n_jobs=2)
    m.fit(xtr,ytr)
    p=m.predict_proba(xt)[:,1]; y=(p>=.5).astype(int)
    met={'Acurácia':accuracy_score(yt,y),'Precisão':precision_score(yt,y,zero_division=0),'Recall':recall_score(yt,y,zero_division=0),'F1':f1_score(yt,y,zero_division=0),'ROC-AUC':roc_auc_score(yt,p)}
    return m,met,confusion_matrix(yt,y,labels=[0,1]),len(xtr),len(xt),float(max(yt.mean(),1-yt.mean()))

def prever(m,df):
    r=validar(df).copy()
    r['probabilidade_pct']=m.predict_proba(r[XCOL])[:,1]*100
    r['nivel']=np.select([r.probabilidade_pct>=70,r.probabilidade_pct>=40],['Alto','Moderado'],default='Baixo')
    return r.sort_values('probabilidade_pct',ascending=False).reset_index(drop=True)
