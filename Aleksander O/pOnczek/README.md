# pOnczek — Next-Gen 64K / 96K / 128K Agentic Tokenizer (PL / EN / Python / Structured)

**pOnczek** to rodzina byte-level BPE tokenizerów (`65 536` / `98 304` / `131 072` tokenów) zaprojektowana pod dwujęzyczne modele PL/EN (1.8B–20B+) z naciskiem na **pracę agentową, Pythona/kod i formaty strukturalne** (JSON, YAML, TOML, XML, MCP, logi, stack traces).

- `tokenizer.json` (= `tokenizer-v2-64k.json`) — **pOnczek-v2-64k (REKOMENDOWANY MAIN)** (`65 536` tokenów = `42 752` base + `22 528` superwords + `256` structural; rozszerzony o FineMath-4+/LaTeX + EU DE/FR/ES, `97/100` Safety Score)
- `tokenizer-v1-64k.json` — **pOnczek-v1-64k** (`65 536` tokenów, archiwalny build bazowy #1 w PRIMARY na 43 domenach)
- `tokenizer-96k.json` — **pOnczek-96k** (`98 304` tokenów)
- `tokenizer-128k.json` — **pOnczek-128k** (`131 072` tokenów)
- `tokenizer_config.json` + `special_tokens_map.json` — pełna zgodność z `AutoTokenizer.from_pretrained(...)` (HF / `multilingual-tokenizer-leaderboard`).

Tokeny sterujące (`<|im_start|>`, `<|im_end|>`, `<|tool_call_start|>`, `<|think_start|>` itd.) zachowują kompatybilne ID na końcu słownika (ostatnie 256 pozycji, jak w Slayer v8 i `Ania/tok64k`).

```python
from tokenizers import Tokenizer

tk = Tokenizer.from_file("tokenizer.json")
tk.encode_special_tokens = True  # tekst niezaufany nie może wstrzyknąć tokenów sterujących
ids = tk.encode("Zażółć gęślą jaźń", add_special_tokens=False).ids
```

> **Uwaga metodologiczna:** wszystkie poniższe liczby mierzą kompresję (BPT = bajty na token) oraz higienę tokenizera na ściśle odseparowanych danych OOD. Nie zastępują one treningu porównawczego modeli (BPB / MBPP / tool-calling accuracy).

---

## Wyniki: CEL (PL / EN / Kod) oraz pełny zestaw OOD (BPT ↑ lepiej)

Zero overlapu z korpusem treningowym: osobne shardy `FineWeb-2 PL` (`001_00000`) i `FineWeb-Edu EN` (`001_00000`), produkcyjny kod Pythona (`slayer1b`), prawdziwe sesje agentowe (`baseline_3011`) oraz formaty strukturalne OOD (MCP JSON-RPC, YAML, TOML, XML, logi, stack traces).

| Tokenizer | Vocab | PL | EN | Code | **CEL (PL/EN/Kod)** | Agent | Struct | **ALL5** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **pOnczek-128k** | 131 072 | **5.531** | **6.002** | **4.076** | **5.203** 🥇 | **5.349** | **3.369** | **4.865** |
| `ania_tok128k` | 131 072 | **5.531** | 5.679 | 3.753 | 4.988 | 4.556 | 2.631 | 4.430 |
| **pOnczek-96k** | 98 304 | 5.246 | 5.763 | 3.954 | **4.988** | **5.149** | **3.285** | **4.679** |
| **pOnczek-64k** | **65 536** | 4.844 | **5.412** | **3.788** | **4.681** 🥇 *(64K)* | **4.820** | **3.165** | **4.406** |
| `ania_tok64k` | 65 536 | 4.923 | 5.160 | 3.520 | 4.534 | 4.116 | 2.514 | 4.046 |
| `arek_v8` | 65 536 | 4.740 | 5.150 | 3.442 | 4.444 | 3.628 | 2.752 | 3.942 |
| `DeepSeek-V3` | 128 815 | 3.158 | 4.851 | 3.335 | 3.782 | 3.011 | 2.742 | 3.420 |
| `Qwen3` | 151 669 | 2.977 | 4.741 | 3.497 | 3.739 | 3.019 | 2.533 | 3.353 |
| `Bielik APT4` | 32 000 | 4.246 | 2.845 | 1.814 | 2.968 | 2.583 | 1.559 | 2.609 |

### Porównanie 7-osiowe: pOnczek-v2-64k (main) vs pOnczek-v1-64k vs baseline'y (BPT ↑ lepiej)

| Tokenizer | PL | EN | KOD | **PRIMARY** | EU | MAT | CHAT | STRUCT | **SCORE7** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pOnczek-v2-64k` (main)** | 4.778 | **5.439** | **3.788** | **4.668** | **3.561** | **4.382** | 4.733 | **3.189** | **4.267** 🥇 |
| `pOnczek-v1-64k` | 4.844 | 5.412 | **3.788** | **4.681** | 3.006 | 4.073 | **4.820** | 3.165 | 4.158 |
| `ania_tok64k` | **4.923** | 5.160 | 3.520 | 4.534 | 2.916 | 3.855 | 4.116 | 2.514 | 3.858 |
| `arek_v8` | 4.740 | 5.150 | 3.442 | 4.444 | 2.907 | 3.950 | 3.628 | 2.752 | 3.796 |

### Higiena i bezpieczeństwo (`pOnczek-64k`)
- **Round-trip UTF-8** (polskie znaki, CRLF, emoji, zero-width, control chars, 256 bajtów): **0 błędów**.
- **Special-token injection** (przy `encode_special_tokens=True`): **0 wycieków**.
- **Polski w NFD** (rozłożone ogonki z PDF/Mac): **1.10×** (20% PL korpusu zaugmentowane do NFD, bez normalizera NFC w pliku → pełna zgodność z `llama.cpp`).
- **Prędkość kodowania:** **4.3 MB/s** (najszybszy w stawce, >2× szybciej niż `arek_v8`).

---

## Jak powstał pOnczek

1. **Izolowane nowe linie (`[\r\n]`) i wcięcia (`[^\S\r\n]{1,16}`):** zero sklejeń `\n` z interpunkcją (`);\n`) ani z wcięciem (`\n    `) — kluczowe dla poprawności wcięć w Pythonie i YAML/JSON.
2. **Dwuetapowy SuperBPE wewnątrz linii (Cross-Digit Stage 2):**
   - **Stage 1:** czyste słowa + cyfry dzielone R2L po 1–3 (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`).
   - **Stage 2:** superwordy do 48 bajtów / 8 symboli w obrębie jednej linii (nigdy nie przechodzą przez `\n` ani wielokrotne spacje), mogące łączyć częste wzorce z cyframi (`utf-8`, `v2/`, `2026-`, `HTTP 200`, `Art. 1`).
3. **Korpus (~1,05 GB, 100% licencje permisywne — `results/corpus_manifest.json`):**
   - **32% Kod:** `bigcode/the-stack-smol-xl` (Python, TypeScript, JavaScript, Rust, SQL, Shell).
   - **30% Polski (+20% NFD):** `FineWeb-2 pol_Latn` (ODC-By), `Wikipedia PL`, `Monitor Polski` (CC0-1.0).
   - **22% Angielski:** `FineWeb-Edu` (ODC-By).
   - **16% Agentic & Structured:** `APIGen` (CC-BY-4.0), `Nemotron-Agentic-v1` (CC-BY-4.0) + deterministyczny syntetyk YAML/TOML/XML/JSON-RPC/logi (CC0-1.0).

## Odtworzenie

```sh
python code/build_corpus.py
python code/run_x2.py
python code/run_public_and_scale.py
```

Autor: **Aleksander O** — Fabryka AI / SlayerLab.
