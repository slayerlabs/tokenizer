#!/usr/bin/env python3
"""Orkiestrator rundy v0.2 na maszynie CPU (tylko biblioteka standardowa + moduly tokenizer_lab przez subprocess).

Co robi (po ludzku):
  1. dane: odtwarza 7 zestawow testowych v0.1, probke treningowa v0.1 (dane kontroli K0), zestawy dev EU/CHAT/NOTATION,
     pule treningowe nowych domen o rozmiarze wynikajacym z siatki, dowod rozlacznosci dev vs trening;
  2. kolejka budow: kazdy wariant z siatki (`remote/grid_*.json`) to osobny `tokenizer-train-super`; liczba budow naraz
     wynika z RAM (ok. 22-28 GB na budowe, etap 2 jest jednowatkowy) i rdzeni;
  3. po budowie: bramki a-f (`tokenizer-gates`), bramki B (`tokenizer-bgates`), pomiar 7 osi, porownanie z v0.1 i z V1
     (`tokenizer-eval7`), analiza regresji (`tokenizer-regress`);
  4. wyniki dopisywane na biezaco: results/<wariant>/..., results/summary.md i .json, STATUS.json i STATUS,
     results_partial.tgz po kazdym wariancie; na koncu results_final.tgz i plik DONE.

Zmienne srodowiskowe: GRID (siatka), DRY=1 (suchy przebieg: male dane i slowniki), MB (rozmiar danych w MB, nadpisuje siatke),
MAX_PAR (limit budow naraz), RAM_PER_BUILD_GB (domyslnie 28), RESERVE_GB (zapas RAM, domyslnie 16), RESULTS (katalog wynikow),
ONLY (lista wariantow po przecinku, tylko one), KEEP_MIX=1 (nie kasuj katalogow mieszanek), SKIP_DATA=1 (dane juz sa).
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = os.environ.get("PYTHON", sys.executable)
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUNBUFFERED": "1"}
DRY = os.environ.get("DRY") == "1"
GRID_PATH = Path(os.environ.get("GRID", ROOT / "remote" / "grid_r1.json"))
RESULTS = Path(os.environ.get("RESULTS", ROOT / ("results_dry" if DRY else "results")))
DRY_SCALE = 12288 / 65536  # suchy przebieg: slownik 12288 zamiast 65536 (i 24576 zamiast 131072)
V01_SHA_PREFIX = "7681a765"


def now() -> float:
    return time.time()


def cgroup_limit_gb() -> float | None:
    """Limit pamieci kontenera (cgroup v2/v1); None, gdy brak limitu."""
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(p).read_text().strip()
            if raw and raw != "max":
                v = int(raw)
                if v < (1 << 50):
                    return v / (1 << 30)
        except (OSError, ValueError):
            pass
    return None


def usable_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 4


def total_ram_gb() -> float:
    lim = cgroup_limit_gb()
    host = _host_ram_gb()
    return min(host, lim) if lim else host


def _host_ram_gb() -> float:
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                return int(ln.split()[1]) / 1048576
    except OSError:
        pass
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip()) / (1 << 30)
    except Exception:
        return 64.0


def avail_ram_gb() -> float | None:
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 1048576
    except OSError:
        pass
    return None


def rss_gb(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) / 1048576 if out else 0.0
    except Exception:
        return 0.0


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f"{p.suffix}.{os.getpid()}.{threading.get_ident()}.tmp")  # unikalny: zapisy z wielu watkow
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(p)


class Orchestrator:
    def __init__(self) -> None:
        self.grid = read_json(GRID_PATH)
        self.mb = int(os.environ.get("MB") or (20 if DRY else self.grid["defaults"]["mb"]))
        self.cores = usable_cores()
        self.total_ram = total_ram_gb()
        self.ram_per_build = float(os.environ.get("RAM_PER_BUILD_GB", 8 if DRY else 28))
        self.reserve = float(os.environ.get("RESERVE_GB", 8 if DRY else 16))
        by_ram = int(max(1, (self.total_ram * 0.92 - self.reserve) // self.ram_per_build))
        self.max_par = int(os.environ.get("MAX_PAR") or max(1, min(by_ram, self.cores - 2 if self.cores > 3 else 1)))
        self.lock = threading.RLock()
        self.t0 = now()
        self.phase = "start"
        self.data_status: dict = {}
        self.variants = self.resolve()
        self.state: dict[str, dict] = {v["name"]: {"state": "queued", "note": v.get("note", "")} for v in self.variants}
        self.running: dict[str, int] = {}  # wariant -> pid
        self.built: set[str] = set()
        self.analysed: set[tuple[str, str]] = set()
        self.refs_ready = threading.Event()
        self.analysis_pool = cf.ThreadPoolExecutor(max_workers=int(os.environ.get("ANALYSIS_PAR", 3)))
        self.pending_analyses: list[cf.Future] = []
        self.summary_rows: dict[str, dict] = {}
        RESULTS.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ siatka
    def resolve(self) -> list[dict]:
        g = self.grid
        out = []
        only = [x for x in os.environ.get("ONLY", "").split(",") if x]
        for v in g["variants"]:
            cfg = {**g["defaults"], **v}
            cfg["mix"] = {**g.get("base_mix", {}), **v.get("mix", {})}
            if DRY:
                cfg["total_vocab"] = int(cfg["total_vocab"] * DRY_SCALE)
                cfg["base_vocab"] = int(round(cfg["base_vocab"] * DRY_SCALE / 256) * 256)
            out.append(cfg)
        by = {v["name"]: v for v in out}
        for v in out:  # nested dziedziczy mieszanke po rodzicu
            if v.get("nest_from"):
                if v["nest_from"] not in by and not (RESULTS / v["nest_from"] / "tok" / "tokenizer.json").is_file():
                    raise SystemExit(f"{v['name']}: nest_from={v['nest_from']} nie ma w siatce ani w {RESULTS}")
                if v["nest_from"] in by:
                    if by[v["nest_from"]].get("strict_ws"):
                        v["strict_ws"] = by[v["nest_from"]]["strict_ws"]  # True (letter) albo "nlruns"; superbpe dziedziczy to samo z config.json rodzica
                    if by[v["nest_from"]].get("base_ratio"):
                        v["base_ratio"] = by[v["nest_from"]]["base_ratio"]
                    if by[v["nest_from"]].get("pl_pool"):
                        v["pl_pool"] = by[v["nest_from"]]["pl_pool"]
                    v["mix"] = by[v["nest_from"]]["mix"]
                    v["data"] = by[v["nest_from"]].get("data")
                else:  # rodzic z wczesniejszej rundy: mieszanka z jego mix.json (a nie z base_mix tej siatki)
                    mj = RESULTS / v["nest_from"] / "mix.json"
                    if not mj.is_file():
                        raise SystemExit(f"{v['name']}: brak {mj} (mieszanka rodzica); nest_from wymaga mix.json rodzica")
                    mjd = read_json(mj)
                    v["mix"] = mjd["mix_new_groups_pct"]
                    if mjd.get("base_ratio"):
                        v["base_ratio"] = mjd["base_ratio"]
                    if mjd.get("pl_pool"):
                        v["pl_pool"] = mjd["pl_pool"]
        if only:
            out = [v for v in out if v["name"] in only or v.get("nest_from") in only]
        return out

    # ------------------------------------------------------------------ status
    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with (RESULTS / "orchestrator.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def set(self, name: str, **kw) -> None:
        with self.lock:
            self.state[name].update(kw)
            self.state[name]["updated"] = round(now() - self.t0, 1)
        self.write_status()

    def write_status(self) -> None:
        try:
            self._write_status()
        except Exception as e:  # status nie moze przewrocic orkiestratora
            print(f"UWAGA: nie zapisano STATUS: {e}", flush=True)

    def _write_status(self) -> None:
        with self.lock:
            st = {
                "phase": self.phase, "dry": DRY, "grid": str(GRID_PATH), "round": self.grid.get("round"),
                "elapsed_s": round(now() - self.t0, 1), "updated_unix": int(now()),
                "machine": {"cores": self.cores, "ram_gb": round(self.total_ram, 1), "avail_ram_gb": avail_ram_gb(),
                            "max_parallel_builds": self.max_par, "ram_per_build_gb": self.ram_per_build},
                "data": self.data_status, "running": sorted(self.running), "variants": self.state,
                "counts": {s: sum(1 for v in self.state.values() if v["state"] == s)
                           for s in ("queued", "building", "post", "done", "failed")},
            }
        write_json(RESULTS / "STATUS.json", st)
        lines = [f"faza: {st['phase']}  (zmiana {st['elapsed_s'] / 60:.1f} min od startu)  {'SUCHY PRZEBIEG' if DRY else ''}",
                 f"maszyna: {self.cores} rdzeni, {self.total_ram:.0f} GB RAM, budow naraz do {self.max_par}",
                 f"dane: {json.dumps(self.data_status, ensure_ascii=False)}", ""]
        for n, v in st["variants"].items():
            extra = ""
            if "rss_gb" in v:
                extra += f" RAM {v['rss_gb']:.1f} GB (szczyt {v.get('rss_peak_gb', 0):.1f})"
            if "score" in v:
                extra += f" wynik {v['score']:.4f}"
            if "delta_v01" in v:
                extra += f" vs v0.1 {v['delta_v01']}"
            lines.append(f"{n:10s} {v['state']:9s}{extra} {v.get('error', '')}")
        (RESULTS / "STATUS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ procesy
    def run(self, cmd: list[str], log: Path, name: str | None = None, cwd: Path = ROOT, check: bool = True) -> int:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as lf:
            lf.write(f"$ {' '.join(map(str, cmd))}\n")
            lf.flush()
            p = subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=ENV, stdout=lf, stderr=subprocess.STDOUT)
            if name:
                with self.lock:
                    self.running[name] = p.pid
            peak = 0.0
            while True:
                try:
                    p.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if name:
                    r = rss_gb(p.pid)
                    peak = max(peak, r)
                    self.set(name, rss_gb=round(r, 2), rss_peak_gb=round(peak, 2))
            if name:
                with self.lock:
                    self.running.pop(name, None)
        if check and p.returncode != 0:
            raise RuntimeError(f"polecenie zakonczone kodem {p.returncode}: {' '.join(map(str, cmd))[:200]} (log: {log})")
        return p.returncode

    def mod(self, module: str, *args) -> list[str]:
        return [PY, "-m", f"tokenizer_lab.{module}", *args]

    # ------------------------------------------------------------------ dane
    def data_phase(self) -> None:
        self.phase = "dane"
        logs = RESULTS / "logs"
        raw = ROOT / "data" / "raw"
        mb = self.mb
        self.set_data(step="start")
        work_manifest = ROOT / "data" / "manifest_work.json"
        shutil.copy(ROOT / "data" / "manifest.json", work_manifest)

        def base_tests():
            self.run(self.mod("fetch_eval7", "base-tests", "--out", raw / "test", "--manifest", ROOT / "data" / "manifest.json"),
                     logs / "data_base_tests.log")

        def k0_data():
            # probka 2 v0.1 (z agentem) w rozmiarze mb: dane kontroli K0 i zrodlo starych domen w mieszankach
            self.run(self.mod("fetch_data", "--train-sample-id", "2", "--train-mb", str(mb), "--with-agent",
                              "--out", raw, "--manifest", work_manifest), logs / "data_k0.log")

        def dev():
            ref = ROOT / "data" / "manifest_v02.json"  # dev z repo: ta sama paczka danych we wszystkich rundach
            args = ["--out", raw / "dev7", "--manifest", RESULTS / "manifest_v02.json"]
            if ref.is_file():
                args += ["--verify-against", ref]
            rc = self.run(self.mod("fetch_eval7", "dev", *args), logs / "data_dev.log", check=False)
            self.set_data(dev_sha="zgodne z manifest_v02.json w paczce" if rc == 0 and ref.is_file() else
                          ("brak manifestu w paczce" if not ref.is_file() and rc == 0 else "ROZNE od manifest_v02.json"))
            if rc != 0 and not os.environ.get("ALLOW_DEV_DRIFT"):
                raise RuntimeError("zestaw dev odtworzony tutaj rozni sie od manifestu w paczce (wyniki rund nie bylyby porownywalne); "
                                   "ALLOW_DEV_DRIFT=1 pozwala isc dalej")

        def preflight():
            # test lancucha pobierania: probka 1-20 z agentem musi miec te same sha256 co wpis w manifescie repo
            pre = ROOT / "data" / "manifest_pre.json"
            shutil.copy(ROOT / "data" / "manifest.json", pre)
            self.run(self.mod("fetch_data", "--train-sample-id", "1", "--train-mb", "20", "--with-agent", "--out", raw / "preflight",
                              "--manifest", pre), logs / "data_preflight.log")
            orig = read_json(ROOT / "data" / "manifest.json")["train_samples"].get("1-20-agent")
            new = read_json(pre)["train_samples"]["1-20-agent"]
            if orig:
                bad = [n for n in orig["sources"] if orig["sources"][n]["output"]["txt_sha256"] != new["sources"][n]["output"]["txt_sha256"]]
                self.set_data(preflight="zgodny z manifestem (1-20-agent)" if not bad else f"ROZNY: {bad}")
                if bad:
                    raise RuntimeError(f"preflight: probka 1-20-agent rozni sie od manifestu: {bad}")
            shutil.rmtree(raw / "preflight", ignore_errors=True)

        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(f): n for f, n in ((base_tests, "testy v0.1"), (k0_data, "dane K0"), (dev, "dev EU/CHAT/NOTATION"),
                                                 (preflight, "preflight 1-20"))}
            for fu in cf.as_completed(futs):
                fu.result()
                self.set_data(**{futs[fu]: "ok"})
        self.verify_k0()
        self.set_data(step="pule")
        self.run(self.mod("fetch_eval7", "pools", "--grid", GRID_PATH, "--mb", str(mb), "--pool-dir", raw / "v02pool",
                          "--dev-dir", raw / "dev7", "--test-dir", raw / "test"), logs / "data_pools.log")
        shutil.copy(raw / "v02pool" / "pools.json", RESULTS / "pools_v02.json")
        self.set_data(step="rozlacznosc")
        k0_dir = raw / f"train-2-{mb}-agent"
        rc = self.run(self.mod("fetch_eval7", "check", "--dev-dir", raw / "dev7", raw / "test", "--train-dir",
                               raw / "v02pool", k0_dir, "--json-out", RESULTS / "disjointness_v02.json",
                               "--max-shared-frac", os.environ.get("MAX_SHARED_FRAC", "0.01")),
                      logs / "data_check.log", check=False)
        self.set_data(step="gotowe", rozlacznosc="ok" if rc == 0 else "UWAGA: patrz disjointness_v02.json")
        if rc != 0 and not DRY:
            raise SystemExit("dev nie jest rozlaczny z danymi treningowymi (disjointness_v02.json): stop")

    def set_data(self, **kw) -> None:
        with self.lock:
            self.data_status.update(kw)
        self.write_status()

    def verify_k0(self) -> None:
        """Dane K0 odtworzone wg manifestu musza miec te same sha256 plikow co wpis 2-1000-agent (tylko przy 1000 MB)."""
        if self.mb != 1000:
            self.set_data(k0_sha="pominieto (MB != 1000)")
            return
        orig = read_json(ROOT / "data" / "manifest.json")["train_samples"]["2-1000-agent"]["sources"]
        new = read_json(ROOT / "data" / "manifest_work.json")["train_samples"]["2-1000-agent"]["sources"]
        bad = {n: (orig[n]["output"]["txt_sha256"], new.get(n, {}).get("output", {}).get("txt_sha256")) for n in orig
               if orig[n]["output"]["txt_sha256"] != new.get(n, {}).get("output", {}).get("txt_sha256")}
        self.set_data(k0_sha="zgodne z manifestem" if not bad else f"ROZBIEZNE: {sorted(bad)}")
        write_json(RESULTS / "k0_data_verify.json", {"mismatch": bad})
        if bad:
            self.log(f"UWAGA: dane K0 rozni sie od manifestu: {sorted(bad)}; wynik K0 nie bedzie kontrola platformy")

    # ------------------------------------------------------------------ referencja v0.1
    def ref_phase(self) -> None:
        ref = self.grid["reference"]
        rp = ROOT / ref["tokenizer"]
        if not rp.is_file():
            raise SystemExit(f"brak tokenizera odniesienia {rp}")
        import hashlib
        sha = hashlib.sha256(rp.read_bytes()).hexdigest()
        if not sha.startswith(ref.get("sha256_prefix", "")):
            raise SystemExit(f"tokenizer odniesienia ma sha {sha[:12]}, oczekiwano {ref['sha256_prefix']}")
        out = RESULTS / "_ref"
        try:
            self.measure(ref["name"], rp, out / "pd.csv", out / "measure.log")
            self.log(f"odniesienie {ref['name']} zmierzone")
        except Exception as e:
            self.log(f"BLAD pomiaru odniesienia: {e}")
        finally:
            self.refs_ready.set()

    def measure(self, name: str, tok: Path, csv: Path, log: Path) -> None:
        args = ["--tokenizer", f"{name}={tok}", "--out", csv, "--root", ROOT]
        if DRY:
            args += ["--max-docs", "150"]
        self.run(self.mod("eval7", "measure", *args), log)

    # ------------------------------------------------------------------ jedna budowa
    def build(self, v: dict) -> None:
        name = v["name"]
        d = RESULTS / name
        logs = d / "logs"
        t0 = now()
        raw = ROOT / "data" / "raw"
        d.mkdir(parents=True, exist_ok=True)
        try:
            self.set(name, state="building", started_s=round(t0 - self.t0, 1), stage="mieszanka")
            tok_dir = d / "tok"
            if tok_dir.exists():
                shutil.rmtree(tok_dir)
            if v.get("nest_from"):
                parent = v["nest_from"]
                parent_tok = RESULTS / parent / "tok"
                mix_dir = self.mix_dir_for(v)
            else:
                mix_dir = self.mix_dir_for(v)
            if v.get("data") == "v01":
                indir = raw / f"train-2-{self.mb}-agent"
            else:
                indir = mix_dir
                if not (indir / "_mix.json").is_file():
                    self.run(self.mod("fetch_eval7", "mix", "--name", name, "--mix", ",".join(f"{k}={x}" for k, x in v["mix"].items()),
                                      "--mb", str(self.mb), "--k0-dir", raw / f"train-2-{self.mb}-agent",
                                      "--pool-dir", raw / "v02pool", "--out", indir,
                                      *(["--sample-seed", str(v["sample_seed"])] if v.get("sample_seed") else []),
                                      *(["--base-ratio", ",".join(f"{k}={x}" for k, x in v["base_ratio"].items())] if v.get("base_ratio") else []),
                                      *(["--pl-pool", v["pl_pool"]] if v.get("pl_pool") and v["pl_pool"] != "base" else [])),
                             logs / "mix.log")
                shutil.copy(indir / "_mix.json", d / "mix.json")
                mj = read_json(indir / "_mix.json")
                if mj.get("share_deviation_over_0_5pp") or mj.get("group_shortfall_bytes"):
                    warn = f"mieszanka odbiega od celu: {mj.get('share_deviation_over_0_5pp')} niedobor {mj.get('group_shortfall_bytes')}"
                    self.set(name, mix_warn=warn)
                    self.log(f"{name}: UWAGA {warn}")
            self.set(name, stage="trening")
            args = ["--input", f"{indir}/*.txt", "--output", tok_dir, "--total-vocab", str(v["total_vocab"]),
                    "--nfd-frac", str(v["nfd_frac"]), "--stage2-sample-every", str(v["stage2_sample_every"])]
            if v.get("nest_from"):
                args += ["--nest-from", parent_tok]
            else:
                args += ["--base-vocab", str(v["base_vocab"]), "--scope", v["scope"], "--digits", v["digits"],
                         "--pretokenizer", v["pretokenizer"], "--max-token-bytes", str(v["max_token_bytes"])]
            if v.get("max_super_parts"):
                args += ["--max-super-parts", str(v["max_super_parts"])]
            if v.get("strict_ws"):
                args += ["--strict-ws"] + (["--strict-ws-mode", "nlruns"] if v["strict_ws"] == "nlruns" else [])
            if DRY:
                args += ["--allow-short"]
            self.run(self.mod("superbpe", *args), logs / "train.log", name=name)
            cfg = read_json(tok_dir / "config.json")
            self.set(name, state="post", stage="bramki", build_s=round(now() - t0, 1), sha=cfg["tokenizer_json_sha256"][:12],
                     rss_peak_gb=cfg.get("peak_rss_gb"), timings=cfg.get("timings"))
            if not os.environ.get("KEEP_MIX") and v.get("data") != "v01" and not v.get("nest_from"):
                self.cleanup_mix(name, indir)
            hard_dir = self.harden_tok(tok_dir, logs / "harden.log")
            gargs = [hard_dir / "tokenizer.json", "--json-out", d / "gates.json", "--test-glob", "data/raw/test/*.jsonl",
                     "data/raw/dev7/*.jsonl"]
            if DRY:
                gargs += ["--fuzz-n", "2000", "--max-docs", "150"]
            self.run(self.mod("gates", *gargs), logs / "gates.log", check=False)
            bargs = [tok_dir / "tokenizer.json", "--json-out", d / "bgates.json"]
            if v.get("max_super_parts"):
                bargs += ["--max-parts", str(v["max_super_parts"])]
            if v.get("strict_ws"):
                bargs += ["--strict"] + (["--strict-allow-nlruns"] if v["strict_ws"] == "nlruns" else [])
            self.run(self.mod("bgates", *bargs), logs / "bgates.log", check=False)
            self.set(name, stage="pomiar 7 osi")
            self.measure(name, tok_dir / "tokenizer.json", d / "pd.csv", logs / "measure.log")
            with self.lock:
                self.built.add(name)
            self.set(name, stage="analiza")
            self.try_analyses()
        except Exception as e:  # jeden wariant nie moze zatrzymac reszty
            self.log(f"{name}: BLAD {e}")
            (d / "error.txt").parent.mkdir(parents=True, exist_ok=True)
            (d / "error.txt").write_text(str(e) + "\n", encoding="utf-8")
            self.set(name, state="failed", error=str(e)[:200])
            with self.lock:
                self.running.pop(name, None)

    def harden_tok(self, tok_dir: Path, log: Path) -> Path:
        """Utwardzona kopia `tok_h` obok `tok` (tokenizer.json bez zmian, bajt w bajt); bramki ida na kopii. Bez niej bramka c pada."""
        hard_dir = tok_dir.parent / (tok_dir.name + "_h")
        if hard_dir.exists():
            shutil.rmtree(hard_dir)
        self.run(self.mod("harden", tok_dir, hard_dir), log)
        return hard_dir

    def mix_dir_for(self, v: dict) -> Path:
        key = v["name"] if not v.get("nest_from") else v["nest_from"]
        return ROOT / "data" / "raw" / "mix" / key

    def cleanup_mix(self, name: str, indir: Path) -> None:
        # mieszanke kasujemy po budowie (dysk); dzieci zagniezdzone w siatce odtworza ja z pul
        if any(x.get("nest_from") == name for x in self.variants):
            return
        shutil.rmtree(indir, ignore_errors=True)

    # ------------------------------------------------------------------ analizy
    def try_analyses(self) -> None:
        """Dla kazdego zbudowanego wariantu i kazdego dostepnego odniesienia uruchamia porownanie i analize regresji."""
        with self.lock:
            todo = []
            for v in self.variants:
                n = v["name"]
                if n not in self.built:
                    continue
                for ref in self.grid.get("compare_to", ["v01"]):
                    if ref == n or (n, ref) in self.analysed:
                        continue
                    if ref != self.grid["reference"]["name"] and ref not in self.built:
                        continue
                    self.analysed.add((n, ref))
                    todo.append((n, ref))
        for n, ref in todo:
            self.pending_analyses.append(self.analysis_pool.submit(self.analyse, n, ref))

    def tok_path(self, name: str) -> Path:
        if name == self.grid["reference"]["name"]:
            return ROOT / self.grid["reference"]["tokenizer"]
        return RESULTS / name / "tok" / "tokenizer.json"

    def csv_path(self, name: str) -> Path:
        if name == self.grid["reference"]["name"]:
            return RESULTS / "_ref" / "pd.csv"
        return RESULTS / name / "pd.csv"

    def analyse(self, n: str, ref: str) -> None:
        self.refs_ready.wait()
        d = RESULTS / n
        logs = d / "logs"
        boots = "200" if DRY else "2000"
        try:
            self.run(self.mod("eval7", "compare", "--csv", self.csv_path(ref), self.csv_path(n), "--base", ref, "--variants", n,
                              "--boots", boots, "--json-out", d / f"vs_{ref}.json", "--md-out", d / f"vs_{ref}.md"),
                     logs / f"compare_{ref}.log")
            self.run(self.mod("regress", "--csv", self.csv_path(ref), self.csv_path(n), "--variant", n, "--reference", ref,
                              "--tokenizer", f"{n}={self.tok_path(n)}", f"{ref}={self.tok_path(ref)}", "--boots", boots,
                              "--max-docs", "100" if DRY else "1500", "--root", ROOT, "--out-dir", d / f"regress_vs_{ref}"),
                     logs / f"regress_{ref}.log")
            self.update_summary(n)
        except Exception as e:
            self.log(f"{n} vs {ref}: BLAD analizy {e}")
            self.set(n, error=f"analiza vs {ref}: {str(e)[:150]}")

    def update_summary(self, n: str) -> None:
        d = RESULTS / n
        row: dict = {"name": n, "note": self.state[n].get("note", "")}
        for ref in self.grid.get("compare_to", ["v01"]):
            p = d / f"vs_{ref}.json"
            if p.is_file():
                e = read_json(p)["tokenizers"][n]
                row[f"vs_{ref}"] = {"pct": e["delta"]["pct"], "ci": e["delta"]["ci"], "regressed_axes": e["axes_regressed"],
                                    "axes": {a: x["pct"] for a, x in e["axes_delta"].items()}}
                row["score"] = e["score"]
                row["axes_bpt"] = e["axes"]
        for g in ("gates", "bgates"):
            p = d / f"{g}.json"
            if p.is_file():
                gj = read_json(p)
                row[g] = gj.get("hard_gates_pass") if g == "gates" else gj.get("pass")
        if (d / "bgates.json").is_file():
            row["superwords_over_8_parts"] = read_json(d / "bgates.json")["superwords"].get("over_8_parts")
        cfgp = d / "tok" / "config.json"
        if cfgp.is_file():
            c = read_json(cfgp)
            row.update(sha=c["tokenizer_json_sha256"], build_s=c["timings"].get("total_s"), peak_rss_gb=c.get("peak_rss_gb"))
        with self.lock:
            self.summary_rows[n] = row
            st = {"score": row.get("score")}
            v01 = row.get("vs_v01")
            if v01:
                st["delta_v01"] = f"{v01['pct']:+.2f}% [{v01['ci'][0]:+.2f}; {v01['ci'][1]:+.2f}]"
            self.state[n].update(st)
            if "vs_v01" in row and all((n, r) in self.analysed for r in self.grid.get("compare_to", ["v01"]) if r != n and (r == "v01" or r in self.built)):
                self.state[n]["state"] = "done"
        self.write_summary()
        self.write_status()
        self.partial_tgz()

    def write_summary(self) -> None:
        with self.lock:
            rows = dict(self.summary_rows)
        write_json(RESULTS / "summary.json", rows)
        ref = self.grid["reference"]["name"]
        L = [f"# Podsumowanie rundy {self.grid.get('round')} (wzgledem `{ref}` i `V1`)", "",
             "Wynik = srednia z 7 osi B/tok. Zmiany z przedzialem 95% (bootstrap po dokumentach, parowany).", "",
             "| wariant | wynik | vs v0.1 [95%] | vs V1 [95%] | osie z regresem vs v0.1 | bramki a-f / B | superwordy >8 | sha | czas budowy | RAM szczyt |",
             "|---|---:|---|---|---|---|---:|---|---:|---:|"]
        def f(e):
            return "-" if not e else f"{e['pct']:+.2f}% [{e['ci'][0]:+.2f}; {e['ci'][1]:+.2f}]"
        for n, r in sorted(rows.items(), key=lambda kv: -(kv[1].get("score") or 0)):
            L.append(f"| {n} | {r.get('score', 0):.4f} | {f(r.get('vs_v01'))} | {f(r.get('vs_V1'))} | "
                     f"{', '.join((r.get('vs_v01') or {}).get('regressed_axes', [])) or '-'} | "
                     f"{'OK' if r.get('gates') else 'NIE'} / {'OK' if r.get('bgates') else 'NIE'} | {r.get('superwords_over_8_parts', '-')} | "
                     f"{(r.get('sha') or '')[:8]} | {(r.get('build_s') or 0) / 60:.0f} min | {r.get('peak_rss_gb') or '-'} GB |")
        L += ["", "Per os (zmiana B/tok vs v0.1, %):", "", "| wariant | " + " | ".join(("PL", "EN", "CODE", "EU", "MATH", "CHAT", "NOTATION")) + " |",
              "|---|" + "---:|" * 7]
        for n, r in rows.items():
            ax = (r.get("vs_v01") or {}).get("axes")
            if ax:
                L.append(f"| {n} | " + " | ".join(f"{ax[a]:+.2f}" for a in ("PL", "EN", "CODE", "EU", "MATH", "CHAT", "NOTATION")) + " |")
        k0 = rows.get("K0")
        if k0:
            L += ["", f"Kontrola platformy K0: sha {k0.get('sha', '')[:12]} (oczekiwany prefiks {V01_SHA_PREFIX}): "
                      f"{'ZGODNY' if (k0.get('sha') or '').startswith(V01_SHA_PREFIX) else 'ROZNY (patrz K0/regress_vs_v01 i vs_v01.md)'}"]
        (RESULTS / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    def partial_tgz(self) -> None:
        try:
            with self.lock:
                tmp = RESULTS.parent / (RESULTS.name + "_partial.tgz.tmp")
                with tarfile.open(tmp, "w:gz") as t:
                    t.add(RESULTS, arcname=RESULTS.name, filter=lambda ti: None if ti.name.endswith(".tgz") else ti)
                tmp.replace(RESULTS.parent / (RESULTS.name + "_partial.tgz"))
        except Exception as e:
            self.log(f"UWAGA: results_partial.tgz nie powstal: {e}")

    # ------------------------------------------------------------------ glowna petla
    def schedule(self) -> None:
        self.phase = "budowy"
        queue = [v for v in self.variants]
        threads: list[threading.Thread] = []
        started: set[str] = set()
        while True:
            with self.lock:
                running = len(self.running)
                active = sum(1 for v in self.state.values() if v["state"] == "building")
                observed = max([s.get("rss_peak_gb") or 0 for s in self.state.values()] + [0])
            budget = max(self.ram_per_build, observed * 1.1)
            cap = int(max(1, (self.total_ram * 0.92 - self.reserve) // budget))
            limit = min(self.max_par, cap)
            nxt = None
            for v in queue:
                if v["name"] in started:
                    continue
                par = v.get("nest_from")
                if par and par in {x["name"] for x in self.variants} and par not in self.built:
                    if self.state[par]["state"] == "failed":
                        self.set(v["name"], state="failed", error=f"rodzic {par} nie powstal")
                        started.add(v["name"])
                    continue
                nxt = v
                break
            if nxt is not None and active < limit:
                started.add(nxt["name"])
                self.set(nxt["name"], state="building", stage="start")
                th = threading.Thread(target=self.build, args=(nxt,), daemon=True)
                th.start()
                threads.append(th)
                self.log(f"start {nxt['name']} (aktywne {active + 1}/{limit})")
                time.sleep(2)
                continue
            if nxt is None and all(not t.is_alive() for t in threads):
                break
            self.write_status()
            time.sleep(5)

    def finish(self, failed: bool = False) -> None:
        self.phase = "analizy koncowe"
        self.write_status()
        for fu in list(self.pending_analyses):
            fu.result()
        self.try_analyses()
        for fu in list(self.pending_analyses):
            fu.result()
        for n, s in self.state.items():
            if s["state"] in ("post", "building"):
                self.set(n, state="done")
        self.phase = "koniec"
        self.write_status()
        final = RESULTS.parent / (RESULTS.name + "_final.tgz")
        with tarfile.open(final, "w:gz") as t:
            t.add(RESULTS, arcname=RESULTS.name, filter=lambda ti: None if ti.name.endswith(".tgz") else ti)
        if not failed:
            (RESULTS.parent / "DONE").write_text(time.strftime("%F %T") + "\n", encoding="utf-8")
        self.log(f"koniec{' (po bledzie)' if failed else ''}: {final}")

    def main(self) -> int:
        self.log(f"start: siatka {GRID_PATH.name}, {len(self.variants)} wariantow, MB={self.mb}, budow naraz {self.max_par}, "
                 f"RAM {self.total_ram:.0f} GB, rdzenie {self.cores}{' (SUCHY PRZEBIEG)' if DRY else ''}")
        self.write_status()
        try:
            if not os.environ.get("SKIP_DATA"):
                self.data_phase()
            self.phase = "odniesienie"
            self.write_status()
            ref_thread = threading.Thread(target=self.ref_phase, daemon=True)
            ref_thread.start()
            self.schedule()
            ref_thread.join()
            self.finish()
        except BaseException as e:
            self.phase = f"BLAD: {e}"
            self.write_status()
            (RESULTS.parent / "FAILED").write_text(f"{e}\n", encoding="utf-8")
            try:
                self.finish(failed=True)
            except Exception:
                pass
            raise
        return 0


if __name__ == "__main__":
    if "--sizing" in sys.argv:
        o = Orchestrator()
        print(json.dumps({"cores": o.cores, "ram_gb": round(o.total_ram, 1), "cgroup_limit_gb": cgroup_limit_gb(),
                          "max_parallel_builds": o.max_par, "ram_per_build_gb": o.ram_per_build,
                          "variants": [v["name"] for v in o.variants]}))
        sys.exit(0)
    sys.exit(Orchestrator().main())
