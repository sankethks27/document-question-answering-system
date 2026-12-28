"""Ingest RST, Markdown, text or PDF with original source locations."""
import re, hashlib, json
from pathlib import Path
from .settings import ORIGINAL, PROCESSED
RST_ROLE = re.compile(r':(?:[\w-]+:)?[\w-]+:`([^`]+)`')
RULE = re.compile(r'^([=*~\-^"#+])\1{2,}$')
def clean(line):
    line = RST_ROLE.sub(lambda m: m[1].split(' <')[0].lstrip('~!'), line)
    return line.replace('``','').replace('::',':')
def sections(path):
    if path.suffix.lower()=='.pdf':
        from pypdf import PdfReader
        for n,page in enumerate(PdfReader(path).pages,1):
            yield f'Page {n}',[(i+1,s) for i,s in enumerate((page.extract_text() or '').splitlines()) if s.strip()],n
        return
    ls=path.read_text(encoding='utf-8-sig').splitlines()
    heading=path.stem
    content=[]
    for i,line in enumerate(ls):
        s=line.strip()
        rst_heading=(line==s and bool(s) and i+1<len(ls) and RULE.fullmatch(ls[i+1].strip()) and len(ls[i+1].strip())>=len(s) and not RULE.fullmatch(s))
        md_heading=bool(re.match(r'^#{1,6}\s+\S',s)) if path.suffix=='.md' else False
        if rst_heading or md_heading:
            if content: yield heading,content,None
            heading=clean(s.lstrip('#').strip());content=[]
        elif not RULE.fullmatch(s) and not s.startswith('.. ') and s:
            content.append((i+1,clean(line.rstrip())))
        elif not s and content and content[-1][1]!='':
            content.append((i+1,''))
    if content:yield heading,content,None
def chunk_documents(directory=ORIGINAL, max_words=118, overlap=24):
    if max_words<=overlap or overlap<0:raise ValueError('Invalid chunk parameters')
    result=[]
    for path in sorted(Path(directory).rglob('*')):
        if path.suffix.lower() not in {'.rst','.md','.txt','.pdf'} or 'license' in path.name.lower():continue
        rel=path.relative_to(directory).as_posix()
        url=('https://github.com/python/cpython/blob/v3.12.10/Doc/tutorial/'+path.name if directory==ORIGINAL and path.suffix=='.rst' else None)
        for heading,lines,page in sections(path):
            words=[]
            for line,s in lines:
                words.extend((line,w) for w in s.split())
            for start in range(0,len(words),max_words-overlap):
                window=words[start:start+max_words]
                if len(window)<8 and start>0:break
                if not window:continue
                lo,hi=window[0][0],window[-1][0]
                # Record full bounding lines as provenance; text may begin/end midway through line.
                text=' '.join(w for _,w in window)
                cid=hashlib.sha256(f'{rel}|{page}|{lo}|{hi}|{start}|{text}'.encode()).hexdigest()[:16]
                result.append(dict(id=cid,document=rel,heading=heading,start_line=lo,end_line=hi,page=page,text=text,words=len(window),source_url=(f'{url}#L{lo}-L{hi}' if url else None)))
                if start+max_words>=len(words):break
    return result
def save(chunks,out=PROCESSED/'chunks.jsonl'):
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in chunks),encoding='utf-8')
if __name__=='__main__':
    chunks=chunk_documents();save(chunks);print(len(chunks),'chunks')
