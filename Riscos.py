from pathlib import Path
import hashlib
import io
import pandas as pd
import streamlit as st
from modelo import CAMPOS, XCOL, ALVO, validar, treinar, prever

st.set_page_config(page_title='IA e riscos em projetos',page_icon='📊',layout='wide')
P=Path(__file__).resolve().parent
st.title('IA aplicada à previsão de atrasos em projetos')
st.caption('Atividade 9 • Gestão de Projetos e Criação de Valor • Engenharia Brasil S.A.')
st.info('Desafio: treine uma IA com 1.000 pacotes concluídos, avalie o aprendizado e priorize ações preventivas para 40 pacotes de um novo empreendimento.')
with st.sidebar:
    st.header('Bases da atividade')
    for nome,arquivo in [('Histórico (1.000 pacotes)','historico_1000.csv'),('Novo projeto (40 pacotes)','projeto_40.csv')]:
        st.download_button(nome,(P/arquivo).read_bytes(),arquivo,'text/csv')
    st.caption('Dados inteiramente sintéticos. 1 = atrasou; 0 = não atrasou. As variáveis representam informações disponíveis antes do início do trabalho.')
    st.header('Roteiro • 30 minutos')
    st.markdown('1. Treinar: 8 min\n2. Avaliar: 5 min\n3. Priorizar: 7 min\n4. Simular e decidir: 10 min')

def ler(up,arquivo,demo,treino=False):
    if up is None and not demo: return None,None
    b=up.getvalue() if up is not None else (P/arquivo).read_bytes()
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
