"""One-command reproduction of the frozen tokenizer experiment."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CACHE_FILES = {
    "9b5ad71b2ce5302211f9c61530b329a4922fc6a4": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    "fb374d419588a4632f3f557e76b4b70aebbca790": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Pobierz i ponownie przygotuj korpus; wymaga sieci.")
    parser.add_argument("--retrain", action="store_true", help="Powtórz trening zamiast użyć gotowych tokenizerów.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Tylko sprawdź dane i tokenizery; nie zmieniaj wyników.")
    mode.add_argument("--baselines-only", action="store_true", help="Ponownie zmierz tylko tokenizery OpenAI.")
    args = parser.parse_args()
    if (args.check or args.baselines_only) and (args.prepare or args.retrain):
        parser.error("--check/--baselines-only nie łączy się z --prepare lub --retrain")
    config = json.loads((ROOT / "experiment_config.json").read_text(encoding="utf-8"))
    required_inputs = [*config["variants"].values(), config["test_documents"], "data/corpus_train.jsonl"]
    missing = [name for name in required_inputs if not (ROOT / name).is_file()]
    env = os.environ.copy()
    cache = ROOT / "data/tiktoken_cache"
    if cache.exists():
        for name, digest in CACHE_FILES.items():
            path = cache / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                parser.exit(1, "Niekompletny lub uszkodzony lokalny cache tiktoken.\n")
        env.setdefault("TIKTOKEN_CACHE_DIR", str(cache))
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    env.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))

    def run(script, *arguments):
        subprocess.run([sys.executable, "-u", str(ROOT / script), *arguments], cwd=ROOT, env=env, check=True)

    try:
        if args.check:
            run("train_ab.py", "--artifacts-only" if missing else "--check-only")
            print("Sprawdzenie zakończone. Nie uruchomiono treningu ani oceny.")
            return
        if args.prepare:
            run("prepare_corpus.py")
            run("prepare_ab.py")
        elif missing:
            parser.exit(2, "Brak lokalnych korpusów (nie są dołączone do repozytorium): " +
                        ", ".join(missing) + "\nAby pobrać i przygotować dane, uruchom:\n"
                        "  python run_experiment.py --prepare\n"
                        "Sama kontrola gotowych tokenizerów nie wymaga danych:\n"
                        "  python run_experiment.py --check\n")
        if not args.baselines_only:
            run("train_ab.py", *(["--force"] if args.retrain else []))
        run("evaluate_bpe.py", *(["--baselines-only"] if args.baselines_only else []))
        config = json.loads((ROOT / "experiment_config.json").read_text(encoding="utf-8"))
        output = ROOT / config["results_folder"] / "evaluation"
        result = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        if not result.get("ab_evaluation_complete") or not result.get("external_baselines_complete"):
            parser.exit(1, "Ocena nie jest kompletna. Sprawdź statusy w results/evaluation/evaluation.json.\n")
        for name in ("fertility.png", "token_lengths.png"):
            if (output / name).is_file():
                (ROOT / "report_assets").mkdir(exist_ok=True)
                shutil.copyfile(output / name, ROOT / "report_assets" / name)
        print("Eksperyment zakończony: kompletne A/B i oba tokenizery OpenAI. Raport końcowy: REPORT.md.")
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        parser.exit(1, f"Nie udało się dokończyć eksperymentu: {error}\n")


if __name__ == "__main__":
    main()
