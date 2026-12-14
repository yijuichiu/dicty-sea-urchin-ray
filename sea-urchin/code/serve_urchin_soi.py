"""Serve the local SOI selector and save verified ring/seed selections on D:."""
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
import argparse,json
from urllib.parse import urlparse
from urchin_soi_io import OUT,save_selection,model


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--port",type=int,default=8930);args=parser.parse_args()
    model();OUT.mkdir(parents=True,exist_ok=True)
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*a,**kw):super().__init__(*a,directory=str(OUT),**kw)
        def do_POST(self):
            if urlparse(self.path).path!="/api/soi":self.send_error(404);return
            origin=self.headers.get("Origin")
            if origin not in [None,f"http://127.0.0.1:{args.port}",f"http://localhost:{args.port}"]:
                self.send_error(403,"Use the local SOI viewer origin");return
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 0<length<=2_000_000:raise ValueError("Selection request size is invalid")
                if self.headers.get_content_type()!="application/json":raise ValueError("Expected JSON")
                payload=json.loads(self.rfile.read(length));result=save_selection(payload);code=200
            except (ValueError,KeyError,TypeError,json.JSONDecodeError) as exc:result=dict(ok=False,error=str(exc));code=400
            except Exception as exc:result=dict(ok=False,error=str(exc));code=500
            body=json.dumps(result,ensure_ascii=False).encode();self.send_response(code);self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Cache-Control","no-store");self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
    print(f"SOI viewer: http://127.0.0.1:{args.port}/st11_soi_selector.html",flush=True)
    ThreadingHTTPServer(("127.0.0.1",args.port),Handler).serve_forever()


if __name__=="__main__":main()
