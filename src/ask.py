import argparse,json
from pathlib import Path
from .settings import INDEX
from .qa import QA
def main():
    p=argparse.ArgumentParser(description='Offline document QA with cited context')
    p.add_argument('--question','-q',required=True);p.add_argument('--top-k',type=int,default=5)
    p.add_argument('--method',choices=['hybrid','dense','lexical'],default='hybrid')
    p.add_argument('--extractive',action='store_true',help='Skip LLM generation')
    p.add_argument('--json',action='store_true');p.add_argument('--index',type=Path,default=INDEX);p.add_argument('--threshold',type=float)
    a=p.parse_args();r=QA(index=a.index,threshold=a.threshold).answer(a.question,a.top_k,a.method,not a.extractive)
    if a.json:print(json.dumps(r,indent=2,ensure_ascii=False));return
    print(r['answer'],f"\nMode: {r['status']} | Max cosine: {r['max_dense_score']:.3f}")
    for i,c in enumerate(r['citations'],1):
        print(f"[{i}] {c['document']} | {c['heading']} | lines {c['start_line']}-{c['end_line']}")
        print(c['source_url'] or 'Local document')
if __name__=='__main__':main()
