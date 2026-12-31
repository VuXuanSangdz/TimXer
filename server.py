"""Single-process HTTPS frontend for the An Nhien classroom demonstration."""
import asyncio, hashlib, hmac, os, re, secrets, time
from pathlib import Path
from collections import deque,OrderedDict
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, Response, FileResponse
from starlette.routing import Route, Mount, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect
from jobs import API, UPLOADS, MiB, pack, unpack, validate

PUBLIC=Path(__file__).resolve().parent/'public'
AUTH=os.environ['WORKER_SHA256']
assert re.fullmatch('[0-9a-f]{64}',AUTH)
COOKIE='__Host-annhien'
peer=None
pending={}
traffic=OrderedDict()
paths={v:k for k,v in API.items()}
OFFLINE='Máy xử lý AI đang ngoại tuyến. Vui lòng thử lại khi người trình bày mở phiên demo.'
BUSY='Phiên demo đang bận. Bạn vui lòng chờ một lát rồi thử lại.'

async def connect(ws):
    global peer
    token=ws.headers.get('authorization','')
    if (not re.fullmatch('Bearer [a-f0-9]{64}',token) or
        not hmac.compare_digest(hashlib.sha256(token[7:].encode()).hexdigest(),AUTH)):
        return await ws.close(code=1008)
    if peer is not None:
        return await ws.close(code=1013)
    peer=ws
    try:
        await ws.accept()
        while True:
            meta,body=unpack(await ws.receive_bytes())
            task=pending.get(meta['id'])
            if task is not None and not task.done():
                task.set_result((meta,body))
    except (WebSocketDisconnect,RuntimeError,KeyError,ValueError):
        pass
    finally:
        if peer is ws:
            peer=None
            for task in list(pending.values()):
                if not task.done():
                    task.set_result(None)

def error(msg,code=503):
    return JSONResponse({'detail':msg},status_code=code)

def within_budget(ip,op):
    # Guard the classroom laptop, including when forwarded addresses are absent.
    cutoff=time.monotonic()-60
    key=(ip,op in UPLOADS)
    q=traffic.setdefault(key,deque())
    traffic.move_to_end(key)
    if len(traffic)>2048:
        traffic.popitem(last=False)
    while q and q[0]<cutoff:
        q.popleft()
    if len(q)>=(25 if op in UPLOADS else 150):
        return False
    q.append(time.monotonic())
    return True

async def api(req):
    op=paths.get((req.method,req.url.path))
    if not op:
        return error('Không tìm thấy chức năng.',404)
    worker=peer
    if worker is None:
        return error(OFFLINE)
    if req.headers.get('sec-fetch-site','')=='cross-site' and req.method!='GET':
        return error('Hãy thao tác trực tiếp trên trang An Nhiên.',403)
    origin=req.headers.get('origin')
    if origin and origin!='https://'+req.headers.get('host','') and req.method!='GET':
        return error('Nguồn yêu cầu không hợp lệ.',403)
    if len(pending)>=8 or not within_budget(req.client.host if req.client else '-',op):
        return error(BUSY,429)
    owner=req.cookies.get(COOKIE,'')
    if not re.fullmatch('[0-9a-f]{32}',owner):
        owner=secrets.token_hex(16)
    ident=secrets.token_hex(16)
    ctype=req.headers.get('content-type','') if req.method=='POST' else ''
    limit=UPLOADS.get(op,65536)
    result=asyncio.get_running_loop().create_future()
    pending[ident]=result
    try:
        if int(req.headers.get('content-length','0'))>limit:
            return error('Tệp vượt giới hạn cho phép.',413)
        data=bytearray()
        async for chunk in req.stream():
            if len(data)+len(chunk)>limit:
                return error('Tệp vượt giới hạn cho phép.',413)
            data.extend(chunk)
        validate(op,ctype,data)
        if len(ctype)>190:
            return error('Định dạng không hợp lệ.',400)
        count=max(1,min(100,int(req.query_params.get('limit','20')))) if op=='history' else 20
        if worker is not peer:
            return error(OFFLINE)
        job=pack(dict(id=ident,op=op,ctype=ctype,owner=owner,limit=count),data)
        del data
        await asyncio.wait_for(worker.send_bytes(job),15)
        del job
        reply=await asyncio.wait_for(result,75)
        if reply is None:
            return error(OFFLINE)
        meta,raw=reply
        kind=meta['type']
        if kind not in ('application/json','audio/wav','audio/x-wav','text/html') or (kind=='text/html' and op not in ('docs','redoc')):
            return error('Định dạng phản hồi không hợp lệ.',502)
        resp=Response(raw,status_code=int(meta['status']),media_type=kind)
        if op in ('predict','history','clear'):
            resp.set_cookie(COOKIE,owner,secure=True,httponly=True,samesite='strict',path='/')
        return resp
    except (ValueError, ClientDisconnect):
        return error('Yêu cầu không hợp lệ.',400)
    except (TimeoutError,WebSocketDisconnect,RuntimeError,OSError):
        return error('Kết nối AI tạm gián đoạn, vui lòng thử lại.',503)
    finally:
        pending.pop(ident,None)

async def page(req):
    filename={'/':'call.html','/call':'call.html','/predict':'index.html','/collect':'collect.html'}[req.url.path]
    if peer is None:
        filename='offline.html'
    return FileResponse(PUBLIC/filename)

async def ready(req):
    return JSONResponse({'status':'ok','connected':peer is not None})

app=Starlette(routes=[
    WebSocketRoute('/session',connect),
    Route('/ready',ready),
    *[Route(p,page)for p in ('/','/call','/predict','/collect')],
    Mount('/static',app=StaticFiles(directory=str(PUBLIC))),
    *[Route(p,api,methods=sorted({m for m,path in paths if path==p})) for p in sorted({q for _,q in paths})],
])

from starlette.middleware.base import BaseHTTPMiddleware
async def privacy(req,call_next):
    resp=await call_next(req)
    resp.headers.update({'Cache-Control':'no-store, private','X-Content-Type-Options':'nosniff',
        'Permissions-Policy':'microphone=(self), camera=(), geolocation=()',
        'Referrer-Policy':'no-referrer','X-Robots-Tag':'noindex, nofollow',
        'X-Frame-Options':'DENY','Content-Security-Policy':"frame-ancestors 'none'; base-uri 'self'; object-src 'none'; form-action 'self'"})
    return resp


app.add_middleware(BaseHTTPMiddleware,dispatch=privacy)
