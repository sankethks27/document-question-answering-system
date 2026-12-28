"""Cited RAG with a DistilBERT answer-span reader and FLAN-T5 answer generation."""
import re,json,time
from .settings import INDEX
from .retrieve import Retriever
from .models import Generator,Reader
ABSTAIN='I could not find enough evidence in the indexed documents to answer this question.'
def normalize(text):return ' '.join(re.findall(r'[a-z0-9_]+|//|#',text.lower()))
def contains(text,answer):
    n=normalize(answer)
    return bool(n) and (' '+n+' ') in (' '+normalize(text)+' ')
class QA:
    def __init__(self,index=INDEX,retriever=None,generator=None,reader=None,threshold=None):
        self.retriever=retriever or Retriever(index)
        self.generator=generator;self.reader=reader
        if threshold is None:
            calibration=index/'calibration.json'
            threshold=json.loads(calibration.read_text())['threshold'] if calibration.exists() else .30
        self.threshold=float(threshold)
    def llm(self):
        if self.generator is None:self.generator=Generator()
        return self.generator
    def get_reader(self):
        if self.reader is None:self.reader=Reader()
        return self.reader
    def answer(self,question,k=5,method='hybrid',use_llm=True):
        question=question.strip()
        if not question or len(question)>1000:raise ValueError('Use 1–1000 characters.')
        start=time.perf_counter();hits=self.retriever.search(question,k,method)
        max_score=max(x['dense_score'] for x in hits)
        result={'question':question,'retrieval_method':method,'threshold':self.threshold,'max_dense_score':max_score,'retrieved':hits,'citations':[],'raw_generation':None,'reader_score':None,'reader_span':None}
        def finish(answer,status,citations):
            result.update(answer=answer,status=status,citations=citations,latency_seconds=round(time.perf_counter()-start,4))
            return result
        if max_score<self.threshold:return finish(ABSTAIN,'abstained',[])
        candidate=self.get_reader().read(question,hits)
        if candidate is None:return finish(ABSTAIN,'abstained',[])
        span=candidate['answer'];c=candidate['hit']
        result.update(reader_score=candidate['score'],reader_span=span)
        if use_llm:
            prompt=f"Answer the question based on the passage and extracted answer. Give the short answer without inventing facts.\nQuestion: {question}\nExtracted answer: {span}\nPassage: {c['text']}\nAnswer:"
            gen=self.llm().generate(prompt);result['raw_generation']=gen
            # Accept only the reader span or an exact normalized passage containing that span.
            # This verifies textual provenance, NOT truth or entailment.
            if gen and contains(c['text'],gen) and contains(gen,span):
                return finish(gen,'generated_text_match',[c])
        return finish(span,'reader_evidence',[c])
