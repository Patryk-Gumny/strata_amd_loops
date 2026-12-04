#!/usr/bin/env python3
"""Loop-aware calibration helpers. No engine ABI or routing changes."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import loop_routing_trace as rt

LAYERS, EXPERTS = 48, 512
N = LAYERS * EXPERTS
HEADER = struct.Struct('<4s5I')
PAIR = struct.Struct('<HH')
RECORD = struct.Struct('<ii')

def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(f)

def _digest(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def read_profile(path):
    b = Path(path).read_bytes()
    if len(b) != 24+8*N or HEADER.unpack_from(b) != (b'STRP',1,LAYERS,EXPERTS,N,N):
        raise ValueError(f'{path}: expected complete STRP v1 48x512 profile')
    pairs = list(struct.iter_unpack('<HH', b[24:24+4*N]))
    if len(set(pairs)) != N: raise ValueError('duplicate profile pair')
    table = struct.unpack_from(f'<{N}i',b,24+4*N)
    for i,(l,e) in enumerate(pairs):
        if l >= LAYERS or e >= EXPERTS or table[l*EXPERTS+e] != i:
            raise ValueError('invalid profile inverse table')
    return pairs

def trace_counts(paths, passes=None):
    counts = collections.Counter(); records = collections.Counter()
    for path in paths:
        if passes is None:
            stream=rt.records(path)
        else:
            stream=((layer,ids) for w in rt.windows(path,passes) for layer,rows in w for ids in rows)
        for l,ids in stream:
            records[l]+=1
            counts.update((l,e) for e in ids)
    if len(records)!=LAYERS: raise ValueError('trace set does not cover all 48 layers')
    return counts,records

def atomic(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.')
    try:
        with os.fdopen(fd,'wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def write_profile(path,pairs):
    if len(pairs)!=N or len(set(pairs))!=N or any(not 0<=l<LAYERS or not 0<=e<EXPERTS for l,e in pairs):
        raise ValueError("profile must be a complete physical-pair permutation")
    table=[-1]*N
    for i,(l,e) in enumerate(pairs): table[l*EXPERTS+e]=i
    atomic(path,HEADER.pack(b'STRP',1,LAYERS,EXPERTS,N,N)+b''.join(PAIR.pack(*p) for p in pairs)+struct.pack(f'<{N}i',*table))
    if read_profile(path)!=pairs: raise ValueError('profile roundtrip failed')

def sidecar(adapter,passes):
    return Path(str(adapter)+f'.t{passes}.expert-profile.bin')

def build(a):
    base=read_profile(a.base)
    if not a.confirm_all_passes: raise ValueError('verify engine dump emits all actual core passes, then supply --confirm-all-passes')
    # Each prompt contributes equally by default, independent of output length.
    # Count physical pairs across all passes; no duplicate pass-specific slots.
    counts=collections.Counter(); records=collections.Counter(); score=collections.Counter()
    weights=getattr(a, 'weights', None) or [1.0]*len(a.trace)
    import math
    if len(weights)!=len(a.trace) or any(not math.isfinite(w) or w<=0 for w in weights):
        raise ValueError('supply one positive finite weight per trace')
    if len({Path(p).resolve() for p in a.trace}) != len(a.trace): raise ValueError('duplicate calibration trace')
    for path,weight in zip(a.trace,weights):
        c,r=trace_counts([path], a.passes)
        # For this fork's decode dump all outer layers have equal visits and
        # all core layers have T times that number. Reject incomplete/mixed T traces.
        outer=r[0]
        if not outer or any(r[l]!=outer*(a.passes if 16<=l<32 else 1) for l in range(48)):
            raise ValueError(f'{path}: inconsistent per-layer visit counts for T={a.passes}')
        counts.update(c); records.update(r)
        total=sum(c.values())
        for pair,n in c.items(): score[pair]+=weight*n/total
    ratio=sum(records[l] for l in range(16,32))/16/(sum(records[l] for l in range(48) if not 16<=l<32)/32)
    index={p:i for i,p in enumerate(base)}
    ranked=sorted(base,key=lambda p:(-score[p],index[p]))
    out=Path(a.out) if a.out else sidecar(a.adapter,a.passes)
    if out.resolve()==Path(a.base).resolve(): raise ValueError('refusing to overwrite stock profile')
    write_profile(out,ranked)
    meta={'passes':a.passes,'adapter_sha256':digest(a.adapter),'base_sha256':digest(a.base),'profile_sha256':digest(out),'trace_sha256':{str(p):digest(p) for p in a.trace},'lookups':sum(counts.values()),'records_by_layer':dict(records),'core_outer_ratio':ratio,'all_passes_user_confirmed':True,'trace_weights':weights,'ranking':'weighted normalized per-trace frequency; base tie/fill'}
    atomic(str(out)+'.json',json.dumps(meta,indent=2).encode())
    print(json.dumps(meta,indent=2)); print(out)

def option(args,name):
    found=[]
    for i,x in enumerate(args):
        if x==name:
            if i+1==len(args) or args[i+1].startswith('--'): raise ValueError(f'missing value for {name}')
            found.append(args[i+1])
        elif x.startswith(name+'='): found.append(x.split('=',1)[1])
    if len(found)>1: raise ValueError(f'duplicate {name}')
    return found[0] if found else None

def select(args):
    if option(args,'--expert-profile') is not None: return args
    adapter=option(args,'--loop-adapter')
    if not adapter: return args
    passes=int(option(args,'--loop-passes') or 2)
    if passes<=1: return args
    p=sidecar(adapter,passes)
    if not p.exists(): return args
    m=json.loads(Path(str(p)+'.json').read_text())
    if m['passes']!=passes or m['adapter_sha256']!=digest(adapter) or m['profile_sha256']!=digest(p): raise ValueError('loop profile provenance mismatch')
    read_profile(p)
    return args+['--expert-profile',str(p)]

def replay(a):
    counts,_=trace_counts(a.trace, getattr(a, "passes", None)); total=sum(counts.values())
    for path in (a.base,a.candidate):
        pairs=read_profile(path)
        for slots in a.slots:
            if not 0<slots<=N: raise ValueError('invalid slot count')
            hits=sum(counts[p] for p in pairs[:slots])
            print(json.dumps(dict(profile=str(path),slots=slots,lookups=total,hits=hits,misses=total-hits,hit_rate=hits/total,kind='static replay; not GPU measurement')))

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    b=sub.add_parser('build'); b.add_argument('--base',required=True); b.add_argument('--adapter',required=True); b.add_argument('--passes',type=int,choices=range(2,9),default=2); b.add_argument('--trace',nargs='+',required=True); b.add_argument('--weights',nargs='+',type=float); b.add_argument('--out'); b.add_argument('--confirm-all-passes',action='store_true'); b.set_defaults(fn=build)
    r=sub.add_parser('replay'); r.add_argument('--base',required=True); r.add_argument('--candidate',required=True); r.add_argument('--trace',nargs='+',required=True); r.add_argument('--slots',nargs='+',type=int,default=[7593,7658]); r.add_argument('--passes',type=int,choices=range(1,9)); r.set_defaults(fn=replay)
    l=sub.add_parser('launch'); l.add_argument('argv',nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.cmd=='launch':
        argv=a.argv[1:] if a.argv and a.argv[0]=='--' else a.argv
        if not argv: p.error('launch requires engine command')
        return subprocess.call([argv[0],*select(argv[1:])])
    a.fn(a); return 0

if __name__=='__main__':
    try: sys.exit(main())
    except (ValueError,OSError,KeyError) as e: sys.exit(str(e))
