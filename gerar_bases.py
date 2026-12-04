from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
rng=np.random.default_rng(81)
nomes=['Mobilização','Limpeza do terreno','Levantamento topográfico','Sondagem','Projeto arquitetônico','Projeto estrutural','Licenciamento','Terraplanagem','Drenagem','Fundações','Estrutura de concreto','Estrutura metálica','Alvenaria','Cobertura','Impermeabilização','Instalações elétricas','Instalações hidráulicas','Rede de incêndio','Climatização','Subestação','Cabeamento de dados','Pavimentação','Esquadrias','Vidraçaria','Revestimentos','Pisos industriais','Pintura interna','Pintura externa','Iluminação','Painéis solares','Elevadores','Automação predial','Paisagismo','Sinalização','Comissionamento elétrico','Testes hidráulicos','Testes de incêndio','Treinamento operacional','Limpeza final','Entrega técnica']
def base(n,atual=False):
    d=pd.DataFrame({'id':[f'{"PT" if atual else "H"}-{i+1:04d}' for i in range(n)],'pacote':nomes if atual else rng.choice(nomes,n),'prazo_dias':rng.integers(3,61,n),'custo_reais':rng.integers(5,350,n)*1000,'complexidade':rng.integers(1,6,n),'experiencia_anos':rng.integers(1,16,n),'recursos_pct':rng.integers(45,101,n),'dependencias':rng.integers(0,8,n),'fornecedor_pct':rng.integers(50,101,n),'maturidade':rng.integers(1,6,n)})
    if not atual:
        z=(-.7 + .75*(d.complexidade-3)-.18*(d.experiencia_anos-7)-.065*(d.recursos_pct-75)+.25*(d.dependencias-3)-.045*(d.fornecedor_pct-75)-.65*(d.maturidade-3)+.018*(d.prazo_dias-30)+.000002*(d.custo_reais-150000)+.65*((d.complexidade>=4)&(d.recursos_pct<70)))
        p=1/(1+np.exp(-z)); d['atrasou']=rng.binomial(1,p)
    else:
        for i in [15,13,19,31]: d.loc[i,['complexidade','experiencia_anos','recursos_pct','fornecedor_pct','maturidade','dependencias']]=[5,2,55,60,2,6]
    return d
if __name__=='__main__':
    base(1000).to_csv(P/'historico_1000.csv',index=False)
    base(40,True).to_csv(P/'projeto_40.csv',index=False)
