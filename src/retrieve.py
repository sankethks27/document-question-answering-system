"""Persistent FAISS vector index, SQLite metadata and TF-IDF lexical baseline."""
import json,sqlite3
from pathlib import Path
import numpy as np, faiss
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from .settings import INDEX
from .ingest import chunk_documents,save
from .models import Embedder
def searchable(c):return f"{c['heading']}\n{c['text']}"
def build_index(chunks=None, directory=INDEX, embedder=None):
    chunks=chunk_documents() if chunks is None else chunks
    if not chunks:raise ValueError('No documents to index')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    embedder=embedder or Embedder()
    text=[searchable(c) for c in chunks];vec=embedder.encode(text)
    assert vec.shape==(len(chunks),384)
    faiss.omp_set_num_threads(2)
    idx=faiss.IndexFlatIP(vec.shape[1]);idx.add(np.ascontiguousarray(vec));faiss.write_index(idx,str(directory/'vectors.faiss'))
    with sqlite3.connect(directory/'metadata.sqlite') as db:
        db.execute('DROP TABLE IF EXISTS chunks')
        db.execute('CREATE TABLE chunks (position INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)')
        db.executemany('INSERT INTO chunks VALUES (?,?,?)',[(i,c['id'],json.dumps(c,ensure_ascii=False)) for i,c in enumerate(chunks)])
    vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,token_pattern=r"(?u)\b[\w.]+\b")
    matrix=vectorizer.fit_transform(text)
    joblib.dump((vectorizer,matrix),directory/'lexical.joblib',compress=3)
    np.save(directory/'embeddings.npy',vec)
    return chunks
class Retriever:
    def __init__(self,directory=INDEX,embedder=None):
        self.embedder=embedder or Embedder();directory=Path(directory)
        self.index=faiss.read_index(str(directory/'vectors.faiss'));faiss.omp_set_num_threads(2)
        with sqlite3.connect(directory/'metadata.sqlite') as db:
            self.chunks=[json.loads(x[0]) for x in db.execute('SELECT payload FROM chunks ORDER BY position')]
        self.vectorizer,self.matrix=joblib.load(directory/'lexical.joblib')
        if self.index.ntotal!=len(self.chunks) or self.matrix.shape[0]!=len(self.chunks):raise ValueError('Index metadata mismatch; rebuild.')
    def search(self,question,k=5,method='hybrid'):
        if method not in ('dense','lexical','hybrid'):raise ValueError('Unknown method')
        if not question.strip():raise ValueError('Enter a question')
        k=min(max(1,int(k)),len(self.chunks));n=min(max(20,k),len(self.chunks))
        q=self.embedder.encode([question]);ds,di=self.index.search(q,n)
        lex=(self.matrix@self.vectorizer.transform([question]).T).toarray().ravel()
        lr=np.argsort(-lex,kind='stable')[:n];dense={int(i):float(v) for i,v in zip(di[0],ds[0])}
        if method=='dense':rank=list(map(int,di[0]));scores=dense
        elif method=='lexical':rank=list(map(int,lr));scores={int(i):float(lex[i]) for i in lr}
        else:
            scores={}
            for order in (di[0],lr):
                for r,i in enumerate(order,1):scores[int(i)]=scores.get(int(i),0)+1/(60+r)
            rank=sorted(scores,key=lambda i:(-scores[i],i))
        return [{**self.chunks[i],'rank':r+1,'score':float(scores[i]),'dense_score':float(dense.get(i, np.dot(q[0],self.index.reconstruct(i)))),'lexical_score':float(lex[i])} for r,i in enumerate(rank[:k])]
if __name__=='__main__':
    chunks=build_index();save(chunks);print('Indexed',len(chunks),'chunks')
