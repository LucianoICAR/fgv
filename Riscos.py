import base64
import zlib
import hashlib
import io
import pandas as pd
import streamlit as st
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


st.set_page_config(page_title='IA e riscos em projetos',page_icon='📊',layout='wide')
BASES = {'historico_1000.csv': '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', 'projeto_40.csv': 'eJx1Vdtu3DYQfc9X7AdMAZEiReoxcFPAQAoYTdBXg5Zol4UkbijJMPw3QR+K9Ln9gv2xnpEoOg5g2PCud+dy5sw5o9DT2XVx8XRO7jne9sHN1K3zEm+TdwHv43ge/FPoXe/JP519Cn7qgrt1U5wp+W5Nc5xvz91CvT/7qd++nek+psl3vo9p+250y5q2Iu9uPv9UVZWgX+NdGMKzu/x9+StSbUji44oUNdRYqsho0jlY0scwnv2zO/XxtPiU/IQMRdZyRo0fpclQa6jOGTV99I9uWtzopwU58Rwf0uXrfegiqYZEu2Vq9LKWJAn+J6cq+hSn3j34kYQmWesdlZBkBTdRJHOkppsU//So79KXNSx+ufw7cYcaoFSzY5OkNdKNLdiakubnJa0gxg3UkmzF3qnlDLQSpZHB/N1G7DYOqQ0xgvEqSDeA1chS39JnUOTOg5u2KUDUPi6iFekatRtTxm3pZ9C5j9uSsPVOjKg4qKG2EINPfllBDPb1n5+5VF0Vagyo57VlxED14Zjt1PtTF6cuYWLsmKThLIEx2xZJFr1ykvwuaQSZX4fQOdJIaeuC3/C6rSpJNb0fHjFACghlPqq9fE26ZTHJgknRVbzzicsT0ozcJ90WBM1VJVDTNdSWRu++VyhIl2qvjWxooQKthZyGrqd5cUOm5+SHy7clAf9MNUSg32xmfkj8I/QQ6jpsqTyQzZu2ZCBc0i+jW/rNg1z8hqm7/DP1IZKGj7YUDuWN1CwklTNauhoCvPgyFFZWN0c42mlee8aGZX1a7yDSHAzoxr4xhxR05e589hujcj0OBESRKVMMTfAMGYyUdOMeAycc9cUWvd8AW/MfdRAsa4jjy+r6xNcFlUz2Pm/SMhR1GEAq+h0kouguCjS3TVbqdikg7SI6qUHiI2bcgDBijN+2O2jLJwWXqCqY4d2AewfCexxJlMeJFOwWk20jeMya/XAAN0iZNk3jxafJsWHFflagI7INt2hKvC3x/mmPR1e5T7D5XbV8hor0ZEvXwzqG6WARAzQZzX574LO8JRymGxemy7cwn+Y4uAQjo6FVOz01195Vk+Ph4wGHFGcckeBP6wxjE3+1Hc7MZC3p/brEcYdxOiePh8kA7qkW7RuqgTWAZ3YPYR5xHMCceLFYw3K3RY04Y58w5Ishca3aAw5ZcAhLH4uqNcw+hnkOccqaPBwJ0cOPmSHDia8YanA95+WVEaEK+CSLiAltqv3aHSyZI+eVFQ01haxmu0WmwMONTj4c0CKujesY6sAMFUcCGJMGDg6O2/IkvGcuIFUSjTkuXsvgdHGYqujDtCT/4E7L5Vs38TWFp4XShzwg0+2JoN79D3g2OjM='}

def base_interna(arquivo):
    return zlib.decompress(base64.b64decode(BASES[arquivo]))
st.title('IA aplicada à previsão de atrasos em projetos')
st.caption('Atividade 9 • Gestão de Projetos e Criação de Valor • Engenharia Brasil S.A.')
st.info('Desafio: treine uma IA com 1.000 pacotes concluídos, avalie o aprendizado e priorize ações preventivas para 40 pacotes de um novo empreendimento.')
with st.sidebar:
    st.header('Bases da atividade')
    for nome,arquivo in [('Histórico (1.000 pacotes)','historico_1000.csv'),('Novo projeto (40 pacotes)','projeto_40.csv')]:
        st.download_button(nome,base_interna(arquivo),arquivo,'text/csv')
    st.caption('Dados inteiramente sintéticos. 1 = atrasou; 0 = não atrasou. As variáveis representam informações disponíveis antes do início do trabalho.')
    st.header('Roteiro • 30 minutos')
    st.markdown('1. Treinar: 8 min\n2. Avaliar: 5 min\n3. Priorizar: 7 min\n4. Simular e decidir: 10 min')

def ler(up,arquivo,demo,treino=False):
    if up is None and not demo: return None,None
    b=up.getvalue() if up is not None else base_interna(arquivo)
    try:
        df=pd.read_csv(io.BytesIO(b),sep=None,engine='python',encoding='utf-8-sig')
        return validar(df,treino),hashlib.sha256(b).hexdigest()
    except Exception as e:
        st.error(f'Não foi possível carregar a base: {e}'); return None,None

with st.expander('Entenda as variáveis e o desafio'):
    st.dataframe(pd.DataFrame([{'Coluna':c,'Descrição':v[0],'Mínimo':v[1],'Máximo':v[2]} for c,v in CAMPOS.items()]),hide_index=True,use_container_width=True)
    st.write('Atraso significa término após o prazo planejado. O algoritmo aprende associações históricas, não regras de causalidade. O custo de um atraso não está incluído no modelo.')

t1,t2,t3,t4=st.tabs(['1. Treinar a IA','2. Avaliar o modelo','3. Prever riscos','4. Simular respostas'])
with t1:
    st.subheader('Carregue os exemplos históricos')
    up=st.file_uploader('Base de treinamento CSV',type='csv',key='historico')
    demo=st.checkbox('Utilizar a base histórica fornecida',value=False)
    df,h=ler(up,'historico_1000.csv',demo,True)
    if df is not None:
        a,b,c=st.columns(3); a.metric('Pacotes históricos',len(df)); b.metric('Atrasaram',int(df[ALVO].sum())); c.metric('Não atrasaram',int((df[ALVO]==0).sum()))
        st.dataframe(df.head(10),hide_index=True,use_container_width=True)
    st.markdown('**Random Forest:** combina várias árvores de decisão; cada árvore aprende regras diferentes a partir de exemplos históricos. A combinação reduz a dependência de uma única árvore.')
    a,b,c=st.columns(3)
    arvores=a.select_slider('Árvores',[50,100,200,300],value=200)
    prof=b.slider('Profundidade máxima',2,15,8)
    teste=c.select_slider('Percentual reservado para teste',[20,25,30],value=25)
    assinatura=(h,arvores,prof,teste)
    if st.button('Treinar modelo',type='primary',disabled=df is None):
        with st.spinner('Treinando Random Forest...'):
            st.session_state['treino']=treinar(df,arvores,prof,teste/100)
            st.session_state['assinatura']=assinatura
        st.success('Treinamento concluído. Acesse a aba 2.')
    ativo=df is not None and st.session_state.get('assinatura')==assinatura and 'treino' in st.session_state
    if not ativo: st.warning('Carregue a base e treine o modelo com a configuração atual.')

with t2:
    if not ativo: st.info('Treine o modelo na aba 1.')
    else:
        m,met,mat,ntr,nt,baseline=st.session_state['treino']
        st.subheader('O modelo aprendeu a generalizar?')
        st.write(f'{ntr} registros de treinamento e {nt} de teste, sem sobreposição. Acurácia da classe majoritária no teste: {baseline:.1%}.')
        cols=st.columns(5)
        for col,(k,v) in zip(cols,met.items()): col.metric(k,f'{v:.1%}')
        st.markdown('**Recall:** proporção dos atrasos reais detectados. **Precisão:** proporção dos alertas de atraso que estavam corretos. **ROC-AUC:** capacidade de ordenar casos de atraso acima dos demais. Métricas de classificação usam limiar de 50%.')
        st.subheader('Matriz de confusão')
        st.table(pd.DataFrame(mat,index=['Real: sem atraso','Real: atraso'],columns=['Previsto: sem atraso','Previsto: atraso']))
        st.warning(f'Falsos negativos: {mat[1,0]} atrasos não detectados. Falsos positivos: {mat[0,1]} alertas desnecessários.')
        st.subheader('Importância global das variáveis')
        imp=pd.Series(m.feature_importances_,index=[CAMPOS[c][0] for c in XCOL]).sort_values(ascending=False)
        st.bar_chart(imp)
        st.caption('Importância por redução de impureza: indica contribuição global para as árvores, não causalidade nem explicação individual. O teste é didático, não uma validação para uso real.')

with t3:
    up2=st.file_uploader('Base CSV dos pacotes ainda não iniciados',type='csv',key='atual')
    demo2=st.checkbox('Utilizar a base do novo projeto fornecida',value=False)
    atual,h2=ler(up2,'projeto_40.csv',demo2)
    resultado=None
    if not ativo: st.info('Treine a IA na aba 1 antes de prever.')
    elif atual is not None:
        resultado=prever(m,atual)
        st.subheader('Mapa de exposição ao risco de atraso')
        cols=st.columns(4); cols[0].metric('Pacotes',len(resultado))
        for col,nivel in zip(cols[1:],['Alto','Moderado','Baixo']): col.metric(nivel,int((resultado.nivel==nivel).sum()))
        st.caption('Classificação didática: alto ≥ 70%; moderado ≥ 40% e < 70%; baixo < 40%. Probabilidades estimadas pela Random Forest, sem calibração específica.')
        st.bar_chart(resultado.head(10).assign(rotulo=lambda x:x.id.astype(str)+' — '+x.pacote.astype(str)).set_index('rotulo')['probabilidade_pct'])
        vis=resultado[['id','pacote','probabilidade_pct','nivel']].rename(columns={'id':'ID','pacote':'Pacote de trabalho','probabilidade_pct':'Risco estimado (%)','nivel':'Nível'})
        st.dataframe(vis,hide_index=True,use_container_width=True,column_config={'Risco estimado (%)':st.column_config.ProgressColumn(format='%.1f%%',min_value=0,max_value=100)})
        st.download_button('Exportar previsões CSV',resultado.drop(columns=[ALVO],errors='ignore').to_csv(index=False).encode('utf-8-sig'),'previsoes.csv','text/csv')
        st.write('Selecione os cinco maiores riscos. Considere também o impacto do atraso e se o pacote está no caminho crítico; o modelo estima probabilidade, não prioridade final de risco.')

with t4:
    if resultado is None: st.info('Treine e carregue o novo projeto nas abas anteriores.')
    else:
        st.subheader('E se mudarmos as condições de execução?')
        ids=resultado.id.astype(str).tolist(); nomes=dict(zip(ids,resultado.pacote))
        escolhido=st.selectbox('Pacote a analisar',ids,format_func=lambda i:f'{i} — {nomes[i]}')
        orig=resultado.loc[resultado.id.astype(str)==escolhido].iloc[0]; novo=orig[XCOL].to_frame().T.astype(float)
        st.write('Altere apenas condições que uma ação gerencial poderia modificar. A complexidade, o prazo, o custo e as dependências permanecem fixos nesta simulação.')
        for j,campo in enumerate(['recursos_pct','experiencia_anos','maturidade','fornecedor_pct']):
            titulo,mi,ma=CAMPOS[campo]
            novo.loc[:,campo]=st.slider(titulo,mi,ma,int(orig[campo]),key=f'sim_{h2}_{escolhido}_{campo}')
        p0=float(orig.probabilidade_pct); p1=float(m.predict_proba(novo[XCOL])[0,1]*100)
        a,b,c=st.columns(3); a.metric('Risco original',f'{p0:.1f}%'); b.metric('Risco simulado',f'{p1:.1f}%'); c.metric('Variação',f'{p1-p0:+.1f} p.p.')
        st.table(pd.DataFrame({'Variável':[CAMPOS[c][0] for c in XCOL],'Original':[orig[c] for c in XCOL],'Simulado':[novo.iloc[0][c] for c in XCOL]}))
        st.warning('Simulação de associação, não prova de causalidade. Alterar pontualidade do fornecedor representa selecionar outro fornecedor com histórico diferente. Ações podem ter custos ou gerar novos riscos.')
        st.markdown('### Registro de resposta ao risco')
        acao=st.text_area('Ação preventiva proposta',key=f'acao_{escolhido}')
        resp=st.text_input('Responsável',key=f'resp_{escolhido}')
        prazo=st.text_input('Prazo de implementação',key=f'prazo_{escolhido}')
        impacto=st.selectbox('Impacto de um eventual atraso',['Baixo','Moderado','Alto'],key=f'imp_{escolhido}')
        reg=pd.DataFrame([{'id':escolhido,'pacote':orig.pacote,'risco_original_pct':p0,'risco_simulado_pct':p1,'impacto':impacto,'acao':acao,'responsavel':resp,'prazo':prazo,**{f'cenario_{c}':novo.iloc[0][c] for c in XCOL}}])
        st.download_button('Exportar resposta CSV',reg.to_csv(index=False).encode('utf-8-sig'),'resposta_'+escolhido+'.csv','text/csv',disabled=not all(x.strip() for x in [acao,resp,prazo]))
        st.caption('Entrega: cinco riscos prioritários e justificativa, mais pelo menos uma resposta simulada e registrada.')
