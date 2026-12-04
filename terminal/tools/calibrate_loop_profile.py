#!/usr/bin/env python3
"""Collect disjoint loop calibration/validation prompts using the existing dump collector.

This never overwrites the live base profile or installs a candidate automatically.
Run from an environment with the existing engine and model accessible.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import loop_expert_profile as profile

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent


def indices(value, default, n):
    out = list(default) if value is None else [int(x) for x in value.split(',')]
    if not out or len(set(out)) != len(out) or any(x < 0 or x >= n for x in out):
        raise ValueError('prompt indices must be unique, nonempty and in the corpus')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('outdir', type=Path)
    p.add_argument('--base', required=True, type=Path)
    p.add_argument('--engine', type=Path)
    p.add_argument('--corpus', type=Path, default=ROOT/'tools/bench/profile_corpus.json')
    p.add_argument('--max-new', type=int, default=128)
    p.add_argument('--train', help='comma-separated corpus indices; default all except every fifth')
    p.add_argument('--holdout', help='comma-separated indices; default 4,9,14,...')
    p.add_argument('--slots', type=int, nargs='+', default=[7593,7658])
    a = p.parse_args()
    if a.max_new < 1:
        p.error('--max-new must be positive')
    cfg = json.loads(a.config.read_text(encoding='utf-8-sig'))
    args = list(cfg['args'])
    cwd = Path(cfg.get('cwd') or Path.cwd()).resolve()
    adapter = profile.option(args,'--loop-adapter')
    passes = int(profile.option(args,'--loop-passes') or 2)
    if not adapter or not 2 <= passes <= 8:
        p.error('requires a loop-adapter configuration with T=2..8')
    adapter = (cwd/adapter).resolve()
    if not adapter.is_file():
        p.error(f'adapter not found: {adapter}')
    base = a.base.resolve()
    profile.read_profile(base)
    def remove(name):
        while name in args:
            i = args.index(name)
            if i+1 >= len(args):
                raise ValueError(f'missing value for {name}')
            del args[i:i+2]
    # The source profile is explicit during calibration; no accidental auto-selection.
    for flag in ('--expert-profile','--expert-profile-save','--expert-profile-save-every','--loop-adapter','--loop-passes'):
        remove(flag)
    args += ['--expert-profile',str(base),'--loop-adapter',str(adapter),'--loop-passes',str(passes)]
    cfg['args'] = args
    cfg['args_written'] = list(args)
    cfg.pop('expert_profile_save',None)
    cfg.pop('expert_profile_save_every',None)
    if a.engine:
        cfg['exe'] = str(a.engine.resolve())
    cfg['cwd'] = str(cwd)
    cfg['exe'] = str((cwd/cfg['exe']).resolve())
    cfg['tokenizer'] = str((cwd/cfg['tokenizer']).resolve())
    cfg['lib_dirs'] = [str((cwd/d).resolve()) for d in cfg.get('lib_dirs',[])]
    if not Path(cfg['exe']).is_file():
        p.error(f'engine not found: {cfg["exe"]}')
    corpus = json.loads(a.corpus.read_text(encoding='utf-8'))
    hold = indices(a.holdout,range(4,len(corpus),5),len(corpus))
    train = indices(a.train,(i for i in range(len(corpus)) if i not in hold),len(corpus))
    if set(train)&set(hold):
        p.error('train and held-out prompts must not overlap')
    out = a.outdir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    manifest = {'config':cfg,'train':train,'holdout':hold,'max_new':a.max_new,
                'corpus_sha256':profile.digest(a.corpus),'base_sha256':profile.digest(base),
                'adapter_sha256':profile.digest(adapter),'engine_sha256':profile.digest(cfg['exe'])}
    mf=out/'calibration-manifest.json'
    if mf.exists() and json.loads(mf.read_text(encoding='utf-8'))!=manifest:
        raise ValueError('existing calibration directory belongs to another configuration; choose a fresh directory')
    if not mf.exists() and any(out.iterdir()):
        raise ValueError('refusing to reuse a nonempty directory without a matching manifest')
    mf.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    config=out/'calibration-config.json'
    config.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    for label, ix in (('train',train),('holdout',hold)):
        cmd=[sys.executable,str(TOOLS/'collect_profile_traces.py'),str(config),str(out/label),
             '--corpus',str(a.corpus.resolve()),'--mode','routing','--max-new',str(a.max_new),
             '--only',','.join(map(str,ix))]
        subprocess.run(cmd,check=True)
        for i in ix:
            # Independently validate the full recurrent schedule for each trace.
            profile.trace_counts([out/label/f'c{i:02d}.trace'],passes)
    train_paths=[out/'train'/f'c{i:02d}.trace' for i in train]
    hold_paths=[out/'holdout'/f'c{i:02d}.trace' for i in hold]
    candidate=out/f'expert-profile-loop-t{passes}.bin'
    profile.build(SimpleNamespace(base=base,adapter=adapter,passes=passes,trace=train_paths,
                                  confirm_all_passes=True,out=candidate,weights=None))
    counts,_=profile.trace_counts(hold_paths,passes)
    total=sum(counts.values())
    report={'kind':'held-out static residency replay (not GPU performance)',
            'train_prompts':train,'holdout_prompts':hold,'lookups':total,'comparisons':[]}
    for slots in a.slots:
        if not 0<slots<=profile.N:
            raise ValueError('invalid slot count')
        row={'slots':slots}
        for label,path in (('base',base),('candidate',candidate)):
            hits=sum(counts[p] for p in profile.read_profile(path)[:slots])
            row[label]={'hits':hits,'misses':total-hits,'hit_rate':hits/total}
        report['comparisons'].append(row)
    (out/'heldout-replay.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    print('Candidate:',candidate)
    print('Native auto-selection destination (install only after validation):',profile.sidecar(adapter,passes))


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError,KeyError,subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
