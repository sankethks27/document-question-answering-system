from pathlib import Path
import tempfile,unittest,json,hashlib,sqlite3
import numpy as np
from src.settings import ROOT,DATA,INDEX
from src.ingest import chunk_documents
from src.retrieve import Retriever
from src.models import Reader,Generator
from src.qa import QA,contains,ABSTAIN
from src.evaluate import read_questions,gold_ids
from src.web_app import make_handler
class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever=Retriever();cls.qa=QA(retriever=cls.retriever)
    def test_source_hashes(self):
        rows=json.loads((DATA/'source_manifest.json').read_text())
        for r in rows:
            p=ROOT/r['path'];self.assertEqual(p.stat().st_size,r['bytes']);self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),r['sha256'])
    def test_documents(self):
        self.assertEqual(len({x['document'] for x in self.retriever.chunks}),14)
        self.assertEqual(len({x['id'] for x in self.retriever.chunks}),len(self.retriever.chunks))
    def test_metadata_reconciles(self):
        chunks=chunk_documents();self.assertEqual([x['id'] for x in chunks],[x['id'] for x in self.retriever.chunks])
        self.assertEqual(len(chunks),self.retriever.index.ntotal)
    def test_embeddings(self):
        arr=np.load(INDEX/'embeddings.npy');self.assertEqual(arr.shape,(len(self.retriever.chunks),384));self.assertTrue(np.allclose(np.linalg.norm(arr,axis=1),1,atol=1e-5))
    def test_search_methods(self):
        for method in ('dense','lexical','hybrid'):
            hits=self.retriever.search('Python virtual environment',5,method)
            self.assertEqual(len(hits),5);self.assertEqual([c['rank'] for c in hits],list(range(1,6)));self.assertEqual(len({c['id'] for c in hits}),5)
    def test_source_locations(self):
        for c in self.retriever.chunks:
            self.assertTrue(1<=c['start_line']<=c['end_line']<=len((DATA/'original'/c['document']).read_text().splitlines()))
    def test_benchmark_gold_evidence(self):
        q=read_questions();self.assertEqual(len(q),64);self.assertEqual(len({r['id'] for r in q}),64)
        for r in q:
            if r['answerable']:self.assertTrue(gold_ids(r,self.retriever.chunks))
    def test_reader_returns_source_span(self):
        out=self.qa.answer('Which module creates virtual environments?',use_llm=False)
        self.assertEqual(out['status'],'reader_evidence');self.assertTrue(out['answer'] in out['citations'][0]['text'])
    def test_generator_locally(self):
        g=self.qa.llm();out=g.generate('Question: What colour is the sky? Context: The sky is blue. Answer:');self.assertTrue(out)
    def test_rag_supported(self):
        out=self.qa.answer('Which Python module creates and manages virtual environments?')
        self.assertTrue(out['citations']);self.assertTrue(contains(out['citations'][0]['text'],out['answer']))
        self.assertIsNotNone(out['raw_generation'])
    def test_abstention(self):
        out=self.qa.answer('What is the annual revenue of Zorvex?');self.assertEqual(out['status'],'abstained');self.assertEqual(out['answer'],ABSTAIN);self.assertEqual(out['citations'],[])
    def test_input_validation(self):
        with self.assertRaises(ValueError):self.qa.answer(' ')
        with self.assertRaises(ValueError):self.retriever.search('test',method='unknown')
    def test_custom_document_ingest(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as d:
            p=Path(d);(p/'sample.md').write_text('# Testing\nThe document includes a test sentence about reproducibility.\n')
            (p/'sample.txt').write_text('A plain text document is also supported for indexing and retrieval.\n')
            xs=chunk_documents(p);self.assertEqual({x['document'] for x in xs},{'sample.md','sample.txt'});self.assertTrue(any(x['heading']=='Testing' for x in xs))
    def test_pdf_ingest(self):
        from pypdf import PdfWriter
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as d:
            p=Path(d);w=PdfWriter();w.add_blank_page(width=200,height=200)
            with open(p/'blank.pdf','wb') as f:w.write(f)
            self.assertEqual(chunk_documents(p),[]) # Image-only/blank pages require OCR, deliberately not fabricated.
    def test_handler_contract(self):
        handler=make_handler(self.qa);self.assertTrue(callable(handler.do_GET));self.assertTrue(callable(handler.do_POST))
        html=(ROOT/'app/index.html').read_text();self.assertIn('/api/ask',html);self.assertIn('textContent',html)
if __name__=='__main__':unittest.main()
