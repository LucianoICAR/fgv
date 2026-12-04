import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import graphviz
import base64
import html
import textwrap
from datetime import date, timedelta, datetime, time
from collections import deque

DIA = 8
BASE = date(1970, 1, 5)  # segunda-feira

def slot(d):
    d = pd.Timestamp(d).date()
    while d.weekday() >= 5:
        d += timedelta(days=1)
    semanas, resto = divmod((d - BASE).days, 7)
    return (semanas * 5 + resto) * DIA

def instante(h, fim=False):
    if fim:
        dia, hora = divmod(h - 1, DIA)
        hora += 1
    else:
        dia, hora = divmod(h, DIA)
    semana, dia_semana = divmod(dia, 5)
    return datetime.combine(BASE + timedelta(days=semana*7+dia_semana), time(8)) + timedelta(hours=hora)

def fmt_data(d):
    return d.strftime('%d/%m/%Y %H:%M') if d is not None else '—'

def ordem(c): return tuple(map(int, c.split('.')))
def moeda(v): return f'R$ {v:,.2f}'.replace(',', 'X').replace('.', ',').replace('X', '.')
def esc(s): return html.escape(str(s))

def calcular_rede(items):
    p = {i['Código']: i for i in items if i['Tipo']=='Pacote de Trabalho'}
    if not p: return {}, {}, None, None
    pred = {c: list(dict.fromkeys(i.get('Predecessoras', []))) for c,i in p.items()}
    suc = {c: [] for c in p}
    for c, deps in pred.items():
        for d in deps:
            if d not in p or d == c: raise ValueError(f'Predecessora inválida em {c}: {d}.')
            suc[d].append(c)
    grau = {c: len(v) for c,v in pred.items()}
    fila = deque(sorted((c for c in p if not grau[c]), key=ordem)); topo=[]
    while fila:
        c=fila.popleft(); topo.append(c)
        for s in suc[c]:
            grau[s]-=1
            if grau[s]==0: fila.append(s)
    if len(topo)!=len(p): raise ValueError('Dependências circulares: revise as predecessoras.')
    r={}; origem=min(slot(i['Início informado']) for i in p.values())
    for c in topo:
        i=p[c]; dur=int(i['Horas'])
        if dur<1: raise ValueError(f'Prazo de {c} deve ser positivo.')
        limite=slot(i['Início informado']); es=max([limite]+[r[d]['EF'] for d in pred[c]])
        r[c]={'ES':es,'EF':es+dur,'Restrição':limite,'Duração':dur}
    origem=min(v['ES'] for v in r.values())
    fim=max(v['EF'] for v in r.values())
    for c in reversed(topo):
        lf=min([r[s]['LS'] for s in suc[c]] or [fim]); ls=lf-r[c]['Duração']
        r[c].update(LF=lf,LS=ls,Folga=ls-r[c]['ES'],Crítico=ls==r[c]['ES'])
    return r,suc,origem,fim

def consolidar(items, r):
    res={i['Código']:dict(i, **{'Início':None,'Término':None,'Prazo':0}) for i in items}
    for c in sorted(res,key=lambda c:len(ordem(c)),reverse=True):
        i=res[c]
        if c in r:
            i.update({'Início':r[c]['ES'],'Término':r[c]['EF'],'Prazo':r[c]['Duração']})
        elif i['Tipo']!='Pacote de Trabalho':
            filhos=[v for v in res.values() if v['Pai']==c]
            i['Custo']=sum(v['Custo'] for v in filhos); i['Horas']=sum(v['Horas'] for v in filhos)
            datas=[v for v in filhos if v['Início'] is not None]
            if datas:
                i['Início']=min(v['Início'] for v in datas); i['Término']=max(v['Término'] for v in datas)
                i['Prazo']=i['Término']-i['Início']
    return [res[c] for c in sorted(res,key=ordem)]

def exemplo():
    hoje=date.today(); inicio=instante(slot(hoje)).date()
    def item(c,p,t,n,custo=0,h=0,deps=None):
        return {'Código':c,'Pai':p,'Tipo':t,'Nome':n,'Custo':float(custo),'Horas':h,'Início informado':inicio,'Predecessoras':deps or []}
    return [item('1',None,'Projeto','CONSTRUÇÃO DA CASA'),item('1.1','1','Entrega','ARQUITETURA'),item('1.1.1','1.1','Pacote de Trabalho','Anteprojeto arquitetônico',2500,40),item('1.1.2','1.1','Pacote de Trabalho','Aprovação na prefeitura',1200,16,['1.1.1']),item('1.2','1','Entrega','INFRAESTRUTURA'),item('1.2.1','1.2','Pacote de Trabalho','Limpeza do terreno',800,24),item('1.2.2','1.2','Pacote de Trabalho','Terraplanagem',3500,32,['1.1.2','1.2.1'])]

def diagrama_eap(rows, fechados):
    dot=graphviz.Digraph(format='svg'); dot.attr(rankdir='TB',splines='ortho',nodesep='.25',ranksep='.4'); dot.attr('node',shape='plain',fontname='Arial',fontsize='11'); dot.attr('edge',arrowhead='none',color='#64748b')
    vis=[i for i in rows if not any(i['Código'].startswith(f+'.') for f in fechados)]
    for i in vis:
        c=i['Código']; cor={'Projeto':'#85C1E9','Entrega':'#D6EAF8','Pacote de Trabalho':'#FFFFFF'}[i['Tipo']]
        a,b=i['Início'],i['Término']; nome='<BR/>'.join(esc(s) for s in textwrap.wrap(i['Nome'],32))
        label=f'''<<TABLE BORDER="1" CELLBORDER="1" CELLSPACING="0" CELLPADDING="5" BGCOLOR="{cor}"><TR><TD COLSPAN="2"><B>{esc(c)} {'[+]' if c in fechados else ''}<BR/>{nome}</B></TD></TR><TR><TD>{moeda(i['Custo'])}</TD><TD>Prazo: {i['Prazo']}h</TD></TR><TR><TD COLSPAN="2">Início: {fmt_data(instante(a) if a is not None else None)}</TD></TR><TR><TD COLSPAN="2">Fim: {fmt_data(instante(b,True) if b is not None else None)}</TD></TR></TABLE>>'''
        dot.node(c,label=label)
    for i in vis:
        if i['Tipo']=='Entrega': dot.edge(i['Pai'],i['Código'])
    for i in vis:
        if i['Tipo']=='Pacote de Trabalho': continue
        anterior=i['Código']
        for f in vis:
            if f['Pai']==i['Código'] and f['Tipo']=='Pacote de Trabalho':
                dot.edge(anterior,f['Código']); anterior=f['Código']
    return dot

def diagrama_rede(items,r,suc,origem,fim):
    dot=graphviz.Digraph(format='svg'); dot.attr(rankdir='LR',splines='polyline',nodesep='.35',ranksep='.65'); dot.attr('node',shape='box',style='rounded,filled',fontname='Arial',fontsize='11',color='#64748b',fillcolor='#e0f2fe'); dot.attr('edge',color='#64748b',fontname='Arial',fontsize='10')
    dot.node('START','INÍCIO\n'+fmt_data(instante(origem)),shape='oval',fillcolor='#dbeafe'); dot.node('END','FIM\n'+fmt_data(instante(fim,True)),shape='oval',fillcolor='#dbeafe')
    for i in items:
        c=i['Código']
        if c not in r: continue
        v=r[c]; crit=v['Crítico']; nome='\n'.join(textwrap.wrap(i['Nome'],26)); dot.node(c,f'{c} | {nome}\n{v["Duração"]}h | Folga: {v["Folga"]}h\nInício: {fmt_data(instante(v["ES"]))}\nFim: {fmt_data(instante(v["EF"],True))}',color='#b91c1c' if crit else '#2563eb',fillcolor='#fee2e2' if crit else '#e0f2fe',penwidth='2.5' if crit else '1.2')
        deps=i['Predecessoras']; maxpred=max([r[d]['EF'] for d in deps] or [origem])
        if not deps or v['Restrição']>maxpred:
            espera=v['ES']-origem; dot.edge('START',c,label=f'Espera: {espera}h' if espera else '',style='dashed' if espera else 'solid',color='#b91c1c' if crit else '#64748b',penwidth='2.5' if crit else '1')
        for d in deps:
            crit_edge=crit and r[d]['Crítico'] and r[d]['EF']==v['ES']; dot.edge(d,c,color='#b91c1c' if crit_edge else '#64748b',penwidth='2.5' if crit_edge else '1')
        if not suc[c]: dot.edge(c,'END',color='#b91c1c' if crit and v['EF']==fim else '#64748b',penwidth='2.5' if crit and v['EF']==fim else '1')
    return dot

def mostrar(dot,key):
    zoom=st.slider('Zoom (%)',40,200,100,10,key=key)
    try:
        svg=dot.pipe(format='svg'); b64=base64.b64encode(svg).decode(); components.html(f'<div style="height:570px;overflow:auto;border:1px solid #ddd;background:#fff;padding:12px"><div style="zoom:{zoom/100};width:max-content"><img src="data:image/svg+xml;base64,{b64}"></div></div>',height=600)
        st.download_button('Baixar diagrama SVG',svg,file_name=key+'.svg',mime='image/svg+xml',key='dl_'+key)
    except Exception as e: st.error(f'Graphviz indisponível. Confira packages.txt: {e}')

def main():
    st.set_page_config(page_title='EAP e Caminho Crítico',layout='wide'); st.title('EAP e Caminho Crítico'); st.caption('Escopo • prazo • custo • rede de precedências')
    if 'eap_v2' not in st.session_state: st.session_state.eap_v2=exemplo()
    items=st.session_state.eap_v2
    if 'eap_rev' not in st.session_state: st.session_state.eap_rev=0
    rev=st.session_state.eap_rev
    def salvar(novos):
        try: calcular_rede(novos)
        except ValueError as e: st.error(str(e)); return
        st.session_state.eap_v2=novos; st.session_state.eap_rev+=1; st.rerun()
    pacotes={i['Código']:i['Nome'] for i in items if i['Tipo']=='Pacote de Trabalho'}
    def rot(c): return f'{c} – {pacotes.get(c, next((i["Nome"] for i in items if i["Código"]==c),c))}'
    with st.sidebar:
        st.header('1. Adicionar componente')
        pai=st.selectbox('Componente superior',[i['Código'] for i in items if i['Tipo']!='Pacote de Trabalho'],format_func=rot)
        tipo=st.radio('Tipo',['Entrega','Pacote de Trabalho']); nome=st.text_input('Nome do novo componente')
        custo=0.; horas=0; data=None; deps=[]
        if tipo=='Pacote de Trabalho':
            custo=st.number_input('Custo (R$)',min_value=0.,step=100.); horas=st.number_input('Prazo (horas úteis)',min_value=1,value=8,step=1); data=st.date_input('Data de início (mais cedo)',value=date.today(),format='DD/MM/YYYY'); deps=st.multiselect('Predecessoras (TI)',list(pacotes),format_func=rot)
        if st.button('Adicionar',type='primary'):
            if not nome.strip(): st.error('Informe o nome.')
            else:
                filhos=[int(i['Código'].split('.')[-1]) for i in items if i['Pai']==pai]; c=f'{pai}.{max(filhos,default=0)+1}'
                salvar(items+[{'Código':c,'Pai':pai,'Tipo':tipo,'Nome':nome.strip(),'Custo':custo,'Horas':horas,'Início informado':data,'Predecessoras':deps}])
        st.divider(); st.header('2. Editar ou excluir')
        c=st.selectbox('Componente',[i['Código'] for i in items],format_func=rot); atual=next(i for i in items if i['Código']==c)
        with st.form(f'editar_{c}_{rev}'):
            n=st.text_input('Nome',atual['Nome']); novo=dict(atual,Nome=n.strip())
            if atual['Tipo']=='Pacote de Trabalho':
                novo['Custo']=st.number_input('Custo (R$)',min_value=0.,value=float(atual['Custo'])); novo['Horas']=st.number_input('Prazo (horas úteis)',min_value=1,value=int(atual['Horas'])); novo['Início informado']=st.date_input('Data de início (mais cedo)',value=atual['Início informado'],format='DD/MM/YYYY'); novo['Predecessoras']=st.multiselect('Predecessoras (TI)',[x for x in pacotes if x!=c],default=atual['Predecessoras'],format_func=rot)
            if st.form_submit_button('Salvar alterações'):
                if not n.strip(): st.error('Nome obrigatório.')
                else: salvar([novo if i['Código']==c else i for i in items])
        if c!='1':
            confirmar=st.checkbox('Confirmar exclusão e remoção das dependências associadas',key='confirm_'+c)
            if st.button('Excluir',disabled=not confirmar):
                removidos={i['Código'] for i in items if i['Código']==c or i['Código'].startswith(c+'.')}; salvar([dict(i,Predecessoras=[d for d in i['Predecessoras'] if d not in removidos]) for i in items if i['Código'] not in removidos])
        st.divider(); fechados=st.multiselect('Recolher entregas',[i['Código'] for i in items if i['Tipo']=='Entrega'],format_func=rot)
        if st.button('Novo projeto (limpar)'): salvar([dict(exemplo()[0],Nome='NOVO PROJETO')])
        if st.button('Restaurar exemplo'): salvar(exemplo())
    r,suc,origem,fim=calcular_rede(items); rows=consolidar(items,r); proj=rows[0]
    a,b,c,d=st.columns(4); a.metric('Orçamento',moeda(proj['Custo'])); b.metric('Prazo do projeto',f'{proj["Prazo"]} h úteis'); c.metric('Início',fmt_data(instante(origem) if origem is not None else None)); d.metric('Término',fmt_data(instante(fim,True) if fim is not None else None))
    st.caption('Calendário: segunda a sexta, 08h–16h, 8 horas úteis/dia, sem feriados. Datas informadas são limites de início mais cedo; predecessoras podem deslocar o início. Prazo consolidado = intervalo útil entre primeiro início e último término, não soma das durações.')
    t1,t2,t3=st.tabs(['🌳 Diagrama EAP','📋 Tabela editável','🔗 Diagrama de rede / CPM'])
    with t1: mostrar(diagrama_eap(rows,fechados),'EAP')
    with t2:
        tabela=[]
        for i in rows:
            v=r.get(i['Código']); tabela.append({'Código':i['Código'],'Tipo':i['Tipo'],'Nome':i['Nome'],'Custo (R$)':i['Custo'],'Horas informadas/soma':i['Horas'],'Início informado':i['Início informado'] if v else None,'Início calculado':fmt_data(instante(i['Início']) if i['Início'] is not None else None),'Término calculado':fmt_data(instante(i['Término'],True) if i['Término'] is not None else None),'Prazo útil (h)':i['Prazo'],'Predecessoras':', '.join(i['Predecessoras'])})
        st.dataframe(pd.DataFrame(tabela),hide_index=True,use_container_width=True)
        st.caption('Edite os componentes pela barra lateral ou altere os pacotes em lote abaixo. As entregas e o projeto são consolidados automaticamente.')
        if pacotes:
            dados=pd.DataFrame([{'Código':i['Código'],'Nome':i['Nome'],'Custo':i['Custo'],'Horas':i['Horas'],'Início informado':i['Início informado'],'Predecessoras':', '.join(i['Predecessoras'])} for i in items if i['Código'] in pacotes]); dados['Início informado']=pd.to_datetime(dados['Início informado']).dt.date
            with st.form(f'lote_{rev}'):
                edit=st.data_editor(dados,hide_index=True,use_container_width=True,disabled=['Código'],column_config={'Custo':st.column_config.NumberColumn(min_value=0,required=True),'Horas':st.column_config.NumberColumn(min_value=1,step=1,required=True),'Início informado':st.column_config.DateColumn(format='DD/MM/YYYY',required=True),'Predecessoras':st.column_config.TextColumn(help='Separe códigos por vírgula; vazio = sem predecessoras')})
                if st.form_submit_button('Salvar tabela'):
                    try:
                        novos={}
                        for _,x in edit.iterrows():
                            if pd.isna(x['Nome']) or not str(x['Nome']).strip() or pd.isna(x['Horas']) or pd.isna(x['Custo']) or pd.isna(x['Início informado']): raise ValueError('Preencha todos os campos obrigatórios.')
                            if float(x['Horas'])!=int(x['Horas']) or int(x['Horas'])<1 or float(x['Custo'])<0: raise ValueError('Prazo inteiro positivo e custo não negativo.')
                            novos[x['Código']]={'Nome':str(x['Nome']).strip(),'Custo':float(x['Custo']),'Horas':int(x['Horas']),'Início informado':pd.Timestamp(x['Início informado']).date(),'Predecessoras':[] if pd.isna(x['Predecessoras']) else list(dict.fromkeys(d.strip() for d in str(x['Predecessoras']).split(',') if d.strip()))}
                        salvar([dict(i,**novos.get(i['Código'],{})) for i in items])
                    except (ValueError,TypeError,OverflowError) as e: st.error(str(e))
    with t3:
        if not r: st.info('Adicione pacotes de trabalho para gerar a rede.')
        else:
            st.subheader('Método do Caminho Crítico (CPM)'); st.markdown('🔴 **Crítico:** folga total zero. 🔵 **Não crítico:** possui folga. Arestas vermelhas ligam restrições críticas efetivas; linhas tracejadas representam espera imposta pela data de início. Relação término–início (TI), sem defasagem.')
            mostrar(diagrama_rede(items,r,suc,origem,fim),'Rede_CPM')
            st.write('**Pacotes críticos:** '+', '.join(f'{c} – {pacotes[c]}' for c in sorted(r,key=ordem) if r[c]['Crítico']))
            st.dataframe(pd.DataFrame([{'Código':c,'Pacote':pacotes[c],'Início cedo':fmt_data(instante(v['ES'])),'Fim cedo':fmt_data(instante(v['EF'],True)),'Início tarde':fmt_data(instante(v['LS'])),'Fim tarde':fmt_data(instante(v['LF'],True)),'Folga total (h)':v['Folga'],'Crítico':'Sim' if v['Crítico'] else 'Não','Início deslocado':'Sim' if v['ES']>v['Restrição'] else 'Não'} for c,v in sorted(r.items(),key=lambda x:ordem(x[0]))]),hide_index=True,use_container_width=True)
            st.caption('A rede pode ter múltiplos caminhos críticos. O cálculo não nivela recursos e não representa feriados. O vermelho identifica caminhos críticos considerando também restrições de data.')

if __name__=='__main__': main()
