"""Evaluate retrieval (gold evidence chunks), gating and answer quality on a fixed benchmark."""
import json,time,re,collections
import numpy as np,pandas as pd
from .retrieve import Retriever
from .qa import QA,normalize,contains
from .models import Generator
from .settings import DATA, INDEX, REPORTS
METHODS=('lexical','dense','hybrid')
def read_questions():
    return [json.loads(x) for x in (DATA/'evaluation/questions.jsonl').read_text().splitlines()]
def gold_ids(r,chunks):
    if not r['answerable']:return set()
    ids={x['id'] for x in chunks if x['document']==r['document'] and x['heading']==r['heading'] and r['anchor'].lower() in x['text'].lower()}
    if not ids:raise ValueError(f"Missing answer evidence for {r['id']}")
    return ids
def f1(pred,gold):
    p=normalize(pred).split();g=normalize(gold).split()
    shared=sum((collections.Counter(p)&collections.Counter(g)).values())
    return 2*shared/(len(p)+len(g)) if shared and p and g else 0.
def metrics(rows):
    df=pd.DataFrame(rows);return dict(n=len(df),hit_at_1=float(df['hit_at_1'].mean()),hit_at_3=float(df['hit_at_3'].mean()),hit_at_5=float(df['hit_at_5'].mean()),mrr_at_5=float(df['rr_at_5'].mean()),recall_at_5=float(df['recall_at_5'].mean()))
def run():
    REPORTS.mkdir(exist_ok=True);questions=read_questions();r=Retriever();gold={q['id']:gold_ids(q,r.chunks) for q in questions}
    retrieval=[];cache={}
    for q in questions:
        for method in METHODS:
            hits=r.search(q['question'],5,method);cache[q['id'],method]=hits
            if q['answerable']:
                ids=gold[q['id']];rank=next((i for i,c in enumerate(hits,1) if c['id'] in ids),None)
                retrieval.append(dict(id=q['id'],split=q['split'],method=method,doc=q['document'],gold_ids=';'.join(sorted(ids)),rank=rank,hit_at_1=int(rank==1),hit_at_3=int(rank is not None and rank<=3),hit_at_5=int(rank is not None),rr_at_5=1/rank if rank else 0.,recall_at_5=len(ids & {c['id'] for c in hits})/len(ids)))
    rdf=pd.DataFrame(retrieval);rdf.to_csv(REPORTS/'retrieval_per_question.csv',index=False)
    summary=[]
    for split in ['dev','test','holdout']:
        for method in METHODS:
            rows=[x for x in retrieval if x['split']==split and x['method']==method]
            summary.append(dict(split=split,method=method,**metrics(rows)))
    pd.DataFrame(summary).to_csv(REPORTS/'retrieval_metrics.csv',index=False)
    # Hybrid chosen as the predefined demonstration strategy; tune only the gate using dev scores.
    dev=[(q['answerable'],max(x['dense_score'] for x in cache[q['id'],'hybrid'])) for q in questions if q['split']=='dev']
    candidates=sorted({0.,1.,*[float((a+b)/2) for a,b in zip(sorted(s for _,s in dev),sorted(s for _,s in dev)[1:])]})
    def score(t):
        tp=np.mean([s>=t for a,s in dev if a]);tn=np.mean([s<t for a,s in dev if not a])
        return (tp+tn)/2,tp,tn
    best=max(candidates,key=lambda t:(score(t)[0],score(t)[2],-t))
    calibration={'threshold':best,'dev_balanced_accuracy':float(score(best)[0]),'dev_accept_rate_answerable':float(score(best)[1]),'dev_reject_rate_unanswerable':float(score(best)[2]),'dev_questions':len(dev),'selection':'max balanced accuracy on dev; tie favors rejection then lower threshold'}
    (INDEX/'calibration.json').write_text(json.dumps(calibration,indent=2))
    qa=QA(retriever=r,threshold=best);model=qa.llm()
    results=[];examples=[]
    for q in [x for x in questions if x['split'] in ('test','holdout')]:
        for mode in ['closed_book','reader','rag']:
            st=time.perf_counter()
            if mode=='closed_book':
                answer=model.generate('Answer the following question briefly. Question: '+q['question']+' Answer:')
                response={'answer':answer,'status':'closed_book','citations':[],'raw_generation':answer,'latency_seconds':time.perf_counter()-st,'max_dense_score':None}
            else:response=qa.answer(q['question'],use_llm=mode=='rag')
            a=response['answer'];abst=response['status']=='abstained';citation=any(c['id'] in gold[q['id']] for c in response['citations'])
            # Short exact-match, token F1, and alias-in-answer are distinct; alias containment is not semantic verification.
            rr=dict(id=q['id'],split=q['split'],question=q['question'],mode=mode,answerable=q['answerable'],gold_answers=' | '.join(q['answers']),answer=a,status=response['status'],raw_generation=response['raw_generation'],abstained=abst,exact_match=(max([int(normalize(a)==normalize(x)) for x in q['answers']],default=0) if q['answerable'] else None),token_f1=(max([f1(a,x) for x in q['answers']],default=0) if q['answerable'] else None),alias_match=(any((normalize(a)==normalize(x) if normalize(x) in ('a','f') else contains(a,x)) for x in q['answers']) if q['answerable'] else None),gold_citation=(citation if q['answerable'] else None),citation_count=len(response['citations']),max_dense_score=response['max_dense_score'],latency_seconds=response['latency_seconds'])
            results.append(rr)
            if mode=='rag':examples.append({**response,'split':q['split'],'id':q['id'],'gold_answers':q['answers'],'answerable':q['answerable']})
        print(q['id'],q['question'],repr(results[-1]['answer'])[:170],results[-1]['status'],flush=True)
    df=pd.DataFrame(results);df.to_csv(REPORTS/'qa_per_question.csv',index=False)
    summ=[]
    for (split,mode),g in df.groupby(['split','mode'],sort=False):
        a=g[g.answerable];u=g[~g.answerable]
        summ.append(dict(split=split,mode=mode,n=len(g),answerable_n=len(a),unanswerable_n=len(u),exact_match=float(a.exact_match.mean()),token_f1=float(a.token_f1.mean()),alias_match=float(a.alias_match.mean()),gold_citation_rate=float(a.gold_citation.mean()),answerable_coverage=float((~a.abstained).mean()),unanswerable_rejection=float(u.abstained.mean()),mean_latency_s=float(g.latency_seconds.mean())))
    pd.DataFrame(summ).to_csv(REPORTS/'qa_metrics.csv',index=False)
    (REPORTS/'rag_examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False))
    print('\n',pd.DataFrame(summary).to_string(index=False),'\n',pd.DataFrame(summ).to_string(index=False),'\n',calibration)
if __name__=='__main__':run()
