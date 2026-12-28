import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .settings import REPORTS,PROCESSED,INDEX
P=REPORTS/'figures';P.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','text.color':'#173647','axes.edgecolor':'#cdd9df'})
C=['#5d8195','#14a399','#123f64']
def save(fig,name):
    fig.savefig(P/name,dpi=145,bbox_inches='tight',facecolor='white');plt.close(fig)
def grouped(ax,df,cols,labels,title):
    x=np.arange(len(df));w=.23
    for i,(col,lab) in enumerate(zip(cols,labels)):
        b=ax.bar(x+(i-(len(cols)-1)/2)*w,df[col],w,label=lab,color=C[i]);ax.bar_label(b,labels=[f'{v.get_height():.0%}' for v in b],padding=3,fontsize=8)
    ax.set_xticks(x,[s.replace('_',' ').title() for s in df['method' if 'method' in df else 'mode']]);ax.set_ylim(0,1.13);ax.set_yticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%']);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.set_title(title,loc='left',fontsize=12);ax.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=len(cols))
def main():
    chunks=pd.read_json(PROCESSED/'chunks.jsonl',lines=True)
    r=pd.read_csv(REPORTS/'retrieval_metrics.csv');q=pd.read_csv(REPORTS/'qa_metrics.csv');per=pd.read_csv(REPORTS/'qa_per_question.csv')
    h=r[r.split=='holdout'];t=r[r.split=='test'];hq=q[q.split=='holdout'];tq=q[q.split=='test'];init=pd.read_csv(REPORTS/'initial/qa_metrics.csv')
    counts=chunks.document.str.replace('.rst','',regex=False).value_counts().sort_values()
    fig,ax=plt.subplots(figsize=(8.5,5.8));ax.barh(counts.index,counts.values,color='#178a92');ax.set_xlabel('Chunks');ax.set_title('Document collection by chapter',loc='left');save(fig,'01_corpus_chunks.png')
    conf=[
      (t,['hit_at_1','hit_at_3','hit_at_5'],['Hit@1','Hit@3','Hit@5'],'Initial test retrieval (22 answerable)','02_test_retrieval.png'),
      (h,['hit_at_1','hit_at_3','hit_at_5'],['Hit@1','Hit@3','Hit@5'],'Fresh holdout retrieval (16 answerable)','03_holdout_retrieval.png'),
      (hq,['exact_match','token_f1','alias_match'],['Exact match','Token F1','Alias match'],'Fresh holdout answer quality','04_holdout_answers.png'),
      (hq,['answerable_coverage','unanswerable_rejection','gold_citation_rate'],['Coverage','Rejection','Gold citation'],'Holdout coverage, abstention and citation','05_holdout_grounding.png')]
    for df,cols,labels,title,n in conf:
        fig,ax=plt.subplots(figsize=(8.5,4.5));grouped(ax,df,cols,labels,title);fig.subplots_adjust(bottom=.23);save(fig,n)
    fig,ax=plt.subplots(figsize=(8.4,4.1));p=per[(per.split=='holdout')&(per['mode']=='rag')];cal=json.loads((INDEX/'calibration.json').read_text());a=p[p.answerable].max_dense_score;u=p[~p.answerable].max_dense_score
    ax.scatter(a,np.ones(len(a)),label='Answerable',color='#158f91',alpha=.8,s=45);ax.scatter(u,np.zeros(len(u)),label='Out of scope',color='#c26d4d',alpha=.8,s=45);ax.axvline(cal['threshold'],color='#173647',ls='--',label=f"Dev gate: {cal['threshold']:.3f}");ax.set_yticks([0,1],['Out of scope','Answerable']);ax.set_ylim(-.4,1.4);ax.set_xlabel('Maximum retrieved cosine similarity');ax.set_title('Holdout relevance scores — not confidence probabilities',loc='left');ax.legend(frameon=False,fontsize=8);save(fig,'06_gate_holdout.png')
    fig,ax=plt.subplots(figsize=(8.4,4.2));b=ax.bar(hq['mode'].str.replace('_',' ').str.title(),hq.mean_latency_s,color=C);ax.bar_label(b,fmt='%.2fs',padding=3);ax.set_ylim(0,max(hq.mean_latency_s)*1.3);ax.set_ylabel('Mean seconds');ax.set_title('CPU latency — holdout (machine specific)',loc='left');save(fig,'07_latency.png')
    comp=pd.DataFrame([init[init['mode']=='rag'].iloc[0],tq[tq['mode']=='rag'].iloc[0]]);comp['mode']=['Initial RAG','Revised RAG']
    fig,ax=plt.subplots(figsize=(8.2,4.5));grouped(ax,comp,['exact_match','token_f1','alias_match'],['Exact match','Token F1','Alias match'],'Reader revision — reused initial test (diagnostic)');fig.subplots_adjust(bottom=.24);save(fig,'08_before_after.png')
    fig=plt.figure(figsize=(14,9.5),facecolor='white');gs=fig.add_gridspec(2,2,hspace=.48,wspace=.28,left=.075,right=.95,top=.75,bottom=.12)
    fig.text(.075,.958,'Document Question-Answering System',fontsize=24,weight='bold',color='#123f64');fig.text(.075,.918,'Real CPython docs  |  MiniLM + FAISS + DistilBERT + FLAN-T5  |  Fresh holdout',fontsize=12,color='#46687b')
    best=h[h.method=='hybrid'].iloc[0];res=hq[hq['mode']=='rag'].iloc[0]
    for i,(v,l) in enumerate([(str(chunks.document.nunique()),'Original chapters'),(str(len(chunks)),'Indexed passages'),(f"{best.hit_at_5:.0%}",'Hybrid Hit@5'),(f"{res.exact_match:.1%}",'RAG exact match')]):
        xx=.075+i*.225;fig.text(xx,.857,v,fontsize=23,weight='bold',color='#14878b');fig.text(xx,.828,l,fontsize=10,color='#506b7c')
    for j,(df,cols,labs,title,_) in enumerate(conf[1:]):grouped(fig.add_subplot(gs[j//2,j%2]),df,cols,labs,title)
    ax=fig.add_subplot(gs[1,1]);b=ax.bar(hq['mode'].str.replace('_',' ').str.title(),hq.mean_latency_s,color=C);ax.bar_label(b,fmt='%.2fs',padding=4);ax.set_ylim(0,max(hq.mean_latency_s)*1.25);ax.set_title('CPU latency (machine specific)',loc='left');ax.set_ylabel('Seconds')
    fig.text(.075,.026,'Holdout: 16 answerable + 6 out-of-scope questions. Textual grounding is not correctness. Not production validation.',fontsize=10,color='#506b7c')
    save(fig,'09_document_qa_overview.png');print('Saved',len(list(P.glob('*.png'))),'figures')
if __name__=='__main__':main()
