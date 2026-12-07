"""Run the mini-model comparison on N GPUs and summarize it.

usage:
  python run_queue.py prep  name=path/to/tokenizer.json ...      # tokenize the same text with each tokenizer (CPU)
  python run_queue.py train --gpus 0,1,2,3 --seeds 0,1,2 name ...  # one job per (tokenizer, seed), one GPU per job
  python run_queue.py table name ...                              # BPB per domain, mean +- SE over seeds
Extra arguments after `--` go to train_mini.py (e.g. -- --d 512 --layers 8 --compile).
"""
import argparse, json, math, os, queue, subprocess, sys, threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def prep(pairs, extra):
    procs = []
    for p in pairs:
        name, tok = p.split("=", 1)
        if (HERE / "data" / name / "meta.json").exists():
            print("skip prep", name)
            continue
        procs.append(subprocess.Popen([PY, str(HERE / "prep.py"), "--tok", tok, "--name", name, *extra]))
    assert all(p.wait() == 0 for p in procs)


def train(names, gpus, seeds, extra):
    jobs = queue.Queue()
    for s in seeds:  # seed-major: a partial run still covers every tokenizer
        for n in names:
            if not (HERE / "runs" / f"{n}_s{s}" / "result.json").exists():
                jobs.put((n, s))
    fails = []

    def worker(gpu):
        while True:
            try:
                n, s = jobs.get_nowait()
            except queue.Empty:
                return
            out = HERE / "runs" / f"{n}_s{s}"
            out.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            with open(out / "log.txt", "w") as log:
                r = subprocess.run([PY, str(HERE / "train_mini.py"), "--data", str(HERE / "data" / n), "--seed", str(s),
                                    "--out", str(out), *extra], env=env, stdout=log, stderr=subprocess.STDOUT)
            print(f"gpu{gpu} {n} s{s} -> {'ok' if r.returncode == 0 else 'FAIL'}", flush=True)
            if r.returncode:
                fails.append((n, s))

    ts = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not fails, fails


def table(names):
    rows, groups = [], None
    for n in names:
        res = [json.loads(p.read_text()) for p in sorted((HERE / "runs").glob(f"{n}_s*/result.json"))]
        if not res:
            continue
        groups = groups or list(res[0]["val"])
        cells = []
        for g in groups + ["mean"]:
            v = [sum(r["val"][k]["bpb"] for k in groups) / len(groups) if g == "mean" else r["val"][g]["bpb"] for r in res]
            m = sum(v) / len(v)
            se = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 / math.sqrt(len(v)) if len(v) > 1 else float("nan")
            cells.append(f"{m:.4f} ± {se:.4f}")
        rows.append(f"| {n} | {len(res)} | " + " | ".join(cells) + f" | {res[0]['train_bytes_per_token']:.3f} |")
    head = "| tokenizer | seeds | " + " | ".join(groups + ["mean"]) + " | train B/token |"
    print("\n".join([head, "|" + "---|" * (len(groups) + 4), *rows]))


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "table"])
    ap.add_argument("items", nargs="+")
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        prep(a.items, extra)
    elif a.cmd == "train":
        train(a.items, [int(g) for g in a.gpus.split(",")], [int(s) for s in a.seeds.split(",")], extra)
    else:
        table(a.items)


if __name__ == "__main__":
    main()
