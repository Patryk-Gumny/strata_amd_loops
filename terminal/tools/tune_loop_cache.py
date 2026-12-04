#!/usr/bin/env python3
"""Tune loop expert residency and blocking refill policy with disjoint trace sets.

Uses V3's STRP and recurrent trace readers, not new engine/profile semantics.
A replay is an approximation: fixed slots per layer, immediate same-layer swaps,
no prefill, no offload traffic timing and no cross-request state carryover.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
import loop_expert_profile as profile
import loop_routing_trace as routing
from replay_cache_policy import Policy, adapt_round

N, NE, NL = profile.N, profile.EXPERTS, profile.LAYERS


def trace_paths(values):
    out = []
    for value in values:
        p = Path(value)
        out.extend((sorted(p.glob('*.verify.rtrace')) or sorted(p.glob('*.trace'))) if p.is_dir() else [p])
    if not out:
        raise ValueError('each trace partition must be nonempty')
    return [p.resolve(strict=True) for p in out]


def sparse_trace(path, passes):
    """Aggregate a verifier window by physical pair; distinct counts remain per layer visit.

    This is exact for fixed residency within a window. An expert appearing in two
    recurrent passes counts twice in the distinct-miss proxy, not once.
    """
    out = []
    for window in (routing.extended_windows(path, passes) if str(path).endswith(".rtrace") else routing.windows(path, passes)):
        entries, distinct = [], []
        for layer, rows in window:
            ids = np.asarray(rows, dtype=np.int32)
            if ids.ndim != 2 or not ids.size:
                raise ValueError(f'{path}: invalid routing rows')
            v = ids.ravel() + layer * NE
            entries.append(v)
            distinct.append(np.unique(v))
        ix, cnt = np.unique(np.concatenate(entries), return_counts=True)
        dix, dcnt = np.unique(np.concatenate(distinct), return_counts=True)
        if not np.array_equal(ix, dix):
            raise ValueError('entry and distinct-pair sets differ')
        out.append((ix.astype(np.int32), cnt.astype(np.int32), dcnt.astype(np.int32)))
    return out


def partitions(train, validate, test, passes):
    seen_paths, seen_hash = set(), set()
    groups, manifest = [], {}
    for label, paths in zip(('train', 'validate', 'test'), (train, validate, test)):
        traces = []
        manifest[label] = []
        for path in paths:
            sha = profile.digest(path)
            if path in seen_paths or sha in seen_hash:
                raise ValueError(f'duplicate trace path or content across partitions: {path}')
            seen_paths.add(path)
            seen_hash.add(sha)
            traces.append(sparse_trace(path, passes))
            manifest[label].append({'path': str(path), 'sha256': sha})
        groups.append(traces)
    return groups, manifest


def ranked_candidates(base, train, weights, distinct=False, prefill=None, prefill_weight=0.0, layer_bytes=None):
    """Empirical-Bayes-style rank prior without assuming unavailable stock counts.

    Transfer the sorted training-frequency distribution onto the stock ranking.
    Blend that prior with measured all-pass frequencies; normalize per prompt.
    Weight 0 is V3's frequency ranking; weight 1 is exactly the stock ranking.
    """
    freq = np.zeros(N, np.float64)
    for i, trace in enumerate(train):
        counts = np.zeros(N, np.float64)
        for ix, cnt, dcnt in trace:
            counts[ix] += dcnt if distinct else cnt
        if layer_bytes is not None: counts *= np.repeat(layer_bytes, NE)
        total = counts.sum()
        if total <= 0:
            raise ValueError('empty training trace')
        freq += (1-prefill_weight)*counts / total
        if prefill_weight:
            pf = prefill[i]
            if layer_bytes is not None: pf = {ix: cnt * int(layer_bytes[ix//NE]) for ix,cnt in pf.items()}
            denom = sum(pf.values())
            if not denom: raise ValueError('empty prefill counts')
            for ix, cnt in pf.items(): freq[ix] += prefill_weight*cnt/denom
    freq /= len(train)
    prior = np.zeros(N, np.float64)
    prior[base] = np.sort(freq)[::-1]
    rank = np.empty(N, np.int32)
    rank[base] = np.arange(N, dtype=np.int32)
    return {w: (base.copy() if w == 1 else np.lexsort((rank, -((1-w)*freq+w*prior))).astype(np.int32))
            for w in weights}


def replay(trace, ranked, slots, policy, layer_bytes=None):
    res = np.zeros(N, bool)
    res[ranked[:slots]] = True
    usage = np.zeros(N, np.float64)
    misses = distinct_misses = entries = swaps = 0
    miss_layer = np.zeros(NL, dtype=np.int64)
    refill_bytes = 0
    for w, (ix, cnt, dcnt) in enumerate(trace, 1):
        miss = ~res[ix]
        entries += int(cnt.sum())
        misses += int(cnt[miss].sum())
        distinct_misses += int(dcnt[miss].sum())
        np.add.at(miss_layer, ix[miss]//NE, dcnt[miss])
        usage[ix] += cnt
        if policy.every > 0 and policy.swaps > 0 and w % policy.every == 0:
            before = res.copy() if layer_bytes is not None else None
            swaps += adapt_round(res.reshape(NL, NE), usage.reshape(NL, NE), policy)
            if before is not None: refill_bytes += sum(int(layer_bytes[i//NE]) for i in np.flatnonzero(res & ~before))
            usage *= policy.decay
    result = {'lookups': entries, 'misses': misses, 'distinct_misses': distinct_misses, 'swaps': swaps, 'distinct_misses_by_layer': miss_layer.tolist()}
    if layer_bytes is not None:
        result.update(refill_payload_bytes=refill_bytes, missed_payload_bytes=sum(int(b)*int(n) for b,n in zip(layer_bytes,miss_layer)))
    return result


def metrics(traces, ranked, slots, policy, swap_cost, layer_bytes=None):
    rows = [replay(t, ranked, cap, policy, layer_bytes) for cap in slots for t in traces]
    # Equal weight for each prompt and capacity; no longer generation wins by volume.
    mean = lambda key: sum(r[key]/r['lookups'] for r in rows)/len(rows)
    entry, distinct, refill = (mean(key) for key in ('misses', 'distinct_misses', 'swaps'))
    return {'mean_miss_rate': entry, 'mean_distinct_misses_per_lookup': distinct,
            'mean_swaps_per_lookup': refill, 'cost_proxy': distinct+swap_cost*refill,
            'total_lookups': sum(r['lookups'] for r in rows),
            'total_misses': sum(r['misses'] for r in rows),
            'total_distinct_misses': sum(r['distinct_misses'] for r in rows),
            'total_swaps': sum(r['swaps'] for r in rows),
            'per_capacity': [{'slots': cap, 'prompts': rows[i*len(traces):(i+1)*len(traces)]}
                             for i,cap in enumerate(slots)]}


def policy_dict(p):
    return {'every': p.every, 'swaps': p.swaps, 'decay': p.decay, 'margin': p.margin}


def policy_from(s):
    try:
        every, swaps, decay, margin = s.split(',')
        p = Policy(every=int(every), swaps=int(swaps), decay=float(decay), margin=float(margin))
    except (ValueError, TypeError) as e:
        raise ValueError('policy must be EVERY,SWAPS,DECAY,MIN_GAIN') from e
    if not (0 <= p.every <= 1000000 and 0 <= p.swaps <= 192 and math.isfinite(p.decay) and 0 <= p.decay <= 1
            and math.isfinite(p.margin) and 0 <= p.margin <= 100):
        raise ValueError('policy outside conservative blocking-tier limits')
    return p


def admissible(row, baseline):
    eps = 1e-12
    return (row['mean_miss_rate'] <= baseline['mean_miss_rate']+eps and
            row['mean_distinct_misses_per_lookup'] <= baseline['mean_distinct_misses_per_lookup']+eps and
            row['cost_proxy'] <= baseline['cost_proxy']+eps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', required=True, type=Path)
    p.add_argument('--train', nargs='+', required=True, help='trace files or directories of *.trace')
    p.add_argument('--validate', nargs='+', required=True)
    p.add_argument('--test', nargs='+', required=True)
    p.add_argument('--adapter', type=Path, help='required to emit an experimental profile; otherwise report only')
    p.add_argument('--passes', type=int, choices=range(2,9), default=2)
    p.add_argument('--slots', type=int, nargs='+', default=[7571,7609])
    p.add_argument('--prior', type=float, nargs='+', default=[0,.25,.5,.75,1])
    p.add_argument('--base-policy', default='4,96,0.7,1.5')
    p.add_argument('--policy', action='append', help='repeatable EVERY,SWAPS,DECAY,MIN_GAIN; overrides default sweep')
    p.add_argument('--swap-cost', type=float, default=1.0, help='refill cost in distinct-miss equivalents; proxy, not measured time')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--rank-metric', choices=('entries','distinct','bytes'), default='entries')
    p.add_argument('--prefill-weight', type=float, default=0.0)
    p.add_argument('--layer-bytes', type=Path, help='JSON array of 48 positive expert blob sizes; enables payload diagnostics')
    p.add_argument('--model-id', help='caller supplied model identity, no full-model hash')
    a = p.parse_args()
    layer_bytes = json.loads(a.layer_bytes.read_text()) if a.layer_bytes else None
    if layer_bytes is not None and (not isinstance(layer_bytes,list) or len(layer_bytes)!=NL or any(type(b) is not int or not 0<b<2**40 for b in layer_bytes)):
        raise ValueError('layer-bytes must contain 48 positive integer byte sizes')
    if a.rank_metric == 'bytes' and layer_bytes is None: raise ValueError('bytes ranking requires --layer-bytes')
    if not 0 <= a.prefill_weight <= 1: raise ValueError('prefill weight must be in [0,1]')
    if any(not 0<s<=N for s in a.slots) or len(set(a.slots))!=len(a.slots):
        raise ValueError('invalid or duplicate slot capacities')
    if any(not math.isfinite(w) or not 0<=w<=1 for w in a.prior):
        raise ValueError('prior weights must be in [0,1]')
    if not math.isfinite(a.swap_cost) or a.swap_cost<0:
        raise ValueError('swap cost must be finite and nonnegative')
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError('use a new empty output directory')
    pairs = profile.read_profile(a.base)
    base = np.array([l*NE+e for l,e in pairs], dtype=np.int32)
    (train,val,test), manifest = partitions(*(trace_paths(x) for x in (a.train,a.validate,a.test)),a.passes)
    prefill = None
    if a.prefill_weight:
        prefill = []
        for item in manifest['train']:
            path = item['path']
            if not path.endswith('.verify.rtrace'): raise ValueError('prefill weighting requires RTR1 traces')
            pp = path[:-len('.verify.rtrace')]+'.prefill.rtrace'
            counts, distinct, _ = routing.prefill_counts(pp,a.passes)
            item['prefill_sha256'] = profile.digest(pp)
            prefill.append(distinct if a.rank_metric != 'entries' else counts)
    candidates = ranked_candidates(base,train,sorted(set(a.prior)|{0,1}),a.rank_metric!='entries',prefill,a.prefill_weight,layer_bytes if a.rank_metric=='bytes' else None)
    stock = policy_from(a.base_policy)
    policies = [stock]+[policy_from(s) for s in (a.policy or ['4,48,0.7,1.5','8,96,0.8,1.5','4,96,0.85,2.5','2,48,0.7,1.5','0,0,0.7,1.5'])]
    unique = {tuple(policy_dict(q).values()): q for q in policies}
    policies = list(unique.values())
    baseline = metrics(val,base,a.slots,stock,a.swap_cost,layer_bytes)
    chosen = (1.0,stock,baseline)
    rows = []
    for w,pol in itertools.product(candidates,policies):
        m=metrics(val,candidates[w],a.slots,pol,a.swap_cost,layer_bytes)
        ok=admissible(m,baseline)
        rows.append({'prior_weight':w,'policy':policy_dict(pol),'validation':m,'admissible':ok})
        # Prefer the existing baseline if tied; don't churn the cache for a numerical tie.
        if ok and (m['cost_proxy'],m['mean_miss_rate'],m['mean_swaps_per_lookup']) < (
            chosen[2]['cost_proxy'],chosen[2]['mean_miss_rate'],chosen[2]['mean_swaps_per_lookup']):
            chosen=(w,pol,m)
    w,pol,selected=chosen
    held_base=metrics(test,base,a.slots,stock,a.swap_cost,layer_bytes)
    held_v3=metrics(test,candidates[0],a.slots,stock,a.swap_cost,layer_bytes)
    held=metrics(test,candidates[w],a.slots,pol,a.swap_cost,layer_bytes)
    improved=admissible(held,held_base) and held['mean_miss_rate']<held_base['mean_miss_rate']
    a.out.mkdir(parents=True,exist_ok=True)
    report={'kind':'offline blocking-tier approximation; not GPU throughput', 'passes':a.passes,
            'model_id':a.model_id,'layer_bytes':layer_bytes,'rank_metric':a.rank_metric,'prefill_weight':a.prefill_weight, 'base_sha256':profile.digest(a.base),'partitions':manifest,'slots':a.slots,'swap_cost_proxy':a.swap_cost,
            'validation_baseline':baseline,'validation_sweep':rows,'selected_prior_weight':w,'selected_policy':policy_dict(pol),
            'selected_validation':selected,'test_baseline':held_base,'test_v3_frequency':held_v3,'test_selected':held,
            'heldout_improvement':improved,'automatic_install':False,
            'engine_args':['--adapt-every',str(pol.every),'--adapt-swaps',str(pol.swaps),'--adapt-decay',str(pol.decay),'--adapt-min-gain',str(pol.margin),'--adapt-async','0']}
    if a.adapter:
        adapter_sha=profile.digest(a.adapter)
        out=a.out/'candidate.experimental.bin'
        ranked=[divmod(int(i),NE) for i in candidates[w]]
        profile.write_profile(out,ranked)
        meta={'model_id':a.model_id,'dimensions':{'layers':NL,'experts_per_layer':NE},'passes':a.passes,'adapter_sha256':adapter_sha,'base_sha256':report['base_sha256'],
              'profile_sha256':profile.digest(out),'training':manifest,'prior_weight':w,'policy':policy_dict(pol),
              'heldout_improvement':improved,'experimental':True}
        profile.atomic(str(out)+'.json',json.dumps(meta,indent=2).encode())
        report['candidate_profile']=str(out.resolve())
        report['adapter_sha256']=adapter_sha
    profile.atomic(a.out/'tuning-report.json',json.dumps(report,indent=2).encode())
    print(json.dumps({k:report[k] for k in ('selected_prior_weight','selected_policy','heldout_improvement','engine_args')},indent=2))
    for name in ('test_baseline','test_v3_frequency','test_selected'):
        print(name, {k:round(report[name][k],6) for k in ('mean_miss_rate','mean_distinct_misses_per_lookup','mean_swaps_per_lookup','cost_proxy')})
    print('Experimental only: benchmark the selected profile/policy on hardware; never auto-install from replay.')


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError,KeyError) as exc:
        sys.exit(str(exc))
