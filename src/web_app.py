"""Loopback-only browser application; no cloud API calls or telemetry."""
import argparse,json,threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from .settings import ROOT,INDEX
from .qa import QA
def make_handler(qa):
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def send(self,code,body,content_type):
            self.send_response(code);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def send_json(self,code,data):self.send(code,json.dumps(data,ensure_ascii=False).encode(),'application/json; charset=utf-8')
        def do_GET(self):
            if self.path=='/':self.send(200,(ROOT/'app/index.html').read_bytes(),'text/html; charset=utf-8')
            elif self.path=='/api/info':self.send_json(200,{'chunks':len(qa.retriever.chunks),'documents':len({c['document'] for c in qa.retriever.chunks}),'threshold':qa.threshold})
            else:self.send_json(404,{'error':'Not found'})
        def do_POST(self):
            if self.path!='/api/ask':return self.send_json(404,{'error':'Not found'})
            # Reject cross-origin browser requests and excessive bodies.
            origin=self.headers.get('Origin')
            if origin and origin!=f'http://{self.headers.get("Host")}':return self.send_json(403,{'error':'Origin not allowed'})
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 1<=length<=10000:raise ValueError('Invalid request size')
                data=json.loads(self.rfile.read(length))
                q=data.get('question','')
                if not isinstance(q,str) or not q.strip() or len(q)>1000:raise ValueError('Enter a question of 1–1000 characters')
                k=int(data.get('k',5));method=data.get('method','hybrid')
                if not 1<=k<=10:raise ValueError('Top-k must be 1–10')
                if method not in ('hybrid','dense','lexical'):raise ValueError('Invalid retrieval method')
                with lock:result=qa.answer(q,k,method,bool(data.get('use_llm',True)))
                self.send_json(200,result)
            except (ValueError,TypeError,AttributeError,KeyError) as e:self.send_json(400,{'error':str(e)})
            except Exception:self.send_json(500,{'error':'Inference failed. Check the server terminal and model/index files.'});self.log_error('Inference error')
    return Handler
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8501);parser.add_argument('--index',type=Path,default=INDEX);parser.add_argument('--threshold',type=float)
    args=parser.parse_args();qa=QA(args.index,threshold=args.threshold)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(qa));print(f'Open http://127.0.0.1:{args.port} in your browser. Press Ctrl+C to stop.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
