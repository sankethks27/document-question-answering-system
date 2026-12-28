"""Index the included corpus or your own local PDF/RST/Markdown/TXT files."""
from pathlib import Path
import argparse
from .settings import ORIGINAL, INDEX
from .ingest import chunk_documents,save
from .retrieve import build_index
def main():
    p=argparse.ArgumentParser();p.add_argument('--documents',type=Path,default=ORIGINAL);p.add_argument('--index',type=Path,default=INDEX)
    a=p.parse_args();docs=a.documents.resolve();idx=a.index.resolve()
    chunks=chunk_documents(docs);build_index(chunks,idx);save(chunks,idx/'chunks.jsonl')
    if idx!=INDEX and (idx/'calibration.json').exists():(idx/'calibration.json').unlink()
    print(f'Indexed {len(chunks)} chunks in {idx}. Calibrate the abstention threshold for each new corpus.')
if __name__=='__main__':main()
