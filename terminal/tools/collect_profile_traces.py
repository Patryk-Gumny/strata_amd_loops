"""tools/collect_profile_traces.py - routing traces of a varied set of prompts, for tools/make_profile_mix.py.

For every prompt of a corpus (default bench/profile_corpus.json: 45 chat, code, maths, reasoning, writing, science, tool
use and six-language prompts) it runs the engine once (greedy, --max-new tokens) and keeps the routed experts of the
generated text:

    python tools/collect_profile_traces.py CONFIG.json OUTDIR [--corpus FILE] [--max-new 250] [--mode usage|routing]

CONFIG.json is a run config setup wrote (strata-*.json: "exe", "args", "env", "tokenizer", "cwd").  The engine is run as
`exe args... --tokens-file F --max-new N --greedy` (--serve and --batch are dropped).  `--mode usage` (default) is the
SYCL engine's STRATA_USAGE_DUMP=PATH, which counts on the device and works with STRATA_VERIFY_NO_HOST; `--mode routing`
adds `--dump-routing PATH` (the CUDA/HIP engines and the SYCL host path).  Then, for example:

    python tools/make_profile_mix.py OUTDIR/c*.trace:1 --out data/expert-profile-new.bin

A prompt takes a start-up of the engine (20-60 s) and ~10 s of decoding; 45 prompts are ~30 minutes.  The traces are the
generated text's routing only (decode windows); the prompt's own routing is not counted.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_tokenizer as ST  # noqa: E402


def load_tokenizer(tdir):
    tdir = Path(tdir)
    vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    return ST.Tokenizer(toks, (tdir / "merges.txt").read_text(encoding="utf-8").split("\n"),
                        json.loads((tdir / "token_type.json").read_text()))


def drop(args, flag, with_value=False):
    args = list(args)
    while flag in args:
        i = args.index(flag)
        del args[i:i + (2 if with_value else 1)]
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--corpus", default=str(ROOT.parent / "tools" / "bench" / "profile_corpus.json"))
    ap.add_argument("--max-new", type=int, default=250)
    ap.add_argument("--mode", choices=("usage", "routing", "extended"), default="usage")
    ap.add_argument("--only", help="comma-separated prompt numbers (default all)")
    ap.add_argument("--passes", type=int, choices=range(1,9), default=2)
    a = ap.parse_args()
    import loop_routing_trace as rt
    cfg = json.load(open(a.config, encoding="utf-8-sig"))
    tok = load_tokenizer(cfg["tokenizer"])
    corpus = json.load(open(a.corpus, encoding="utf-8"))
    out = Path(a.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    args = drop(drop(cfg["args"], "--serve"), "--batch", True)
    only = {int(x) for x in a.only.split(",")} if a.only else None
    env0 = dict(os.environ)
    env0.update({k: str(v) for k, v in cfg.get("env", {}).items()})
    dirs = [str(Path(cfg["exe"]).resolve().parent)] + list(cfg.get("lib_dirs") or [])
    var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    env0[var] = os.pathsep.join(dirs + [env0.get(var, "")])
    args = drop(drop(drop(args, "--dump-routing", True), "--tokens-file", True), "--max-new", True)
    env0.pop("STRATA_ROUTING_EXTENDED", None)
    env0.pop("STRATA_USAGE_DUMP", None)
    args = drop(args, "--dump-routing-extended", True)
    for n, c in enumerate(corpus):
        if only is not None and n not in only:
            continue
        trace = out / f"c{n:02d}.trace"
        prefix = out / f"c{n:02d}"
        phases = [Path(str(prefix)+f".{phase}.rtrace") for phase in ('prefill','verify')]
        if a.mode == 'extended' and all(p.exists() for p in phases):
            rt.prefill_counts(phases[0], a.passes)
            for _ in rt.extended_windows(phases[1], a.passes): pass
            continue
        if a.mode != 'extended' and trace.exists() and trace.stat().st_size > 0:
            continue
        pending = trace.with_suffix(".trace.part")
        pending.unlink(missing_ok=True)
        ids = tok.encode(f"<|im_start|>user\n{c['p']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                         parse_special=True)
        tf = out / f"c{n:02d}.tok"
        tf.write_text(",".join(str(i) for i in ids))
        cmd = [cfg["exe"]] + args + ["--tokens-file", str(tf), "--max-new", str(a.max_new), "--greedy"]
        env = dict(env0)
        if a.mode == "usage":
            env["STRATA_USAGE_DUMP"] = str(pending)
        elif a.mode == 'extended':
            env['STRATA_ROUTING_EXTENDED'] = str(prefix)+'.part'
            for phase in ('prefill','verify'): Path(str(prefix)+f'.part.{phase}.rtrace').unlink(missing_ok=True)
        else:
            cmd += ["--dump-routing", str(pending)]
        print(f"[{n + 1}/{len(corpus)}] {c['d']}: {len(ids)} prompt tokens", flush=True)
        r = subprocess.run(cmd, cwd=cfg.get("cwd") or None, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (out / f"c{n:02d}.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
        if a.mode == 'extended':
            if r.returncode: raise RuntimeError(f'engine failed: {r.returncode}; see {prefix}.log')
            pp = [Path(str(prefix)+f'.part.{phase}.rtrace') for phase in ('prefill','verify')]
            rt.prefill_counts(pp[0], a.passes)
            for _ in rt.extended_windows(pp[1], a.passes): pass
            for src,dst in zip(pp,phases): src.replace(dst)
            continue
        if r.returncode != 0 or not pending.exists() or pending.stat().st_size == 0:
            print(f"  failed (rc {r.returncode}): {r.stderr[-300:]}", file=sys.stderr)
            sys.exit(1)
        pending.replace(trace)
    print(f"traces in {out}")


if __name__ == "__main__":
    main()
