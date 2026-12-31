"""Versioned operations for the An Nhien demo. Neither URLs nor raw headers are jobs."""
import json
import re

MiB = 1024 * 1024
API = {
    'health': ('GET','/api/health'), 'model': ('GET','/api/model'),
    'llm': ('GET','/api/llm'), 'history': ('GET','/api/history'),
    'clear': ('DELETE','/api/history'), 'stats': ('GET','/api/collect/stats'),
    'docs': ('GET','/docs'), 'schema': ('GET','/openapi.json'), 'redoc': ('GET','/redoc'),
    **{k: ('POST','/api/'+k) for k in ('calls','intent','personalize','uncertainty','stt','tts','predict','collect')},
}
UPLOADS = {'stt': 8*MiB+65536,'predict':15*MiB+65536,'collect':15*MiB+65536}
CONTENT = re.compile(r'multipart/form-data;\s*boundary=(?:"[a-zA-Z0-9_+.=-]{1,80}"|[a-zA-Z0-9_+.=-]{1,80})',re.I)

def validate(op,content,body):
    if op not in API:
        raise ValueError
    if op in UPLOADS:
        if len(body)>UPLOADS[op] or not CONTENT.fullmatch(content):
            raise ValueError
    elif API[op][0]=='POST':
        if len(body)>65536 or content.split(';')[0].strip().lower()!='application/json':
            raise ValueError
    elif body:
        raise ValueError

def pack(meta,data):
    return json.dumps(meta,separators=(',',':')).encode('ascii')+b'\n'+data

def unpack(data):
    if not isinstance(data, bytes) or b'\n' not in data[:1024]:
        raise ValueError
    hdr,body=data.split(b'\n',1)
    meta=json.loads(hdr)
    if not isinstance(meta,dict) or not re.fullmatch('[a-f0-9]{32}',str(meta.get('id'))):
        raise ValueError
    return meta,body

