# Miniaturki: czy lepszy tokenizer daje lepszy model

Ten sam mały model (~60M parametrów: d=512, 8 warstw, kontekst 1024) uczony od zera z każdym tokenizerem
na **tych samych bajtach tekstu** (2 GB, proporcje PL/EN/kod/matematyka/agent = 35/30/18/7/10), jedna epoka,
3 ziarna. Wynik: bity na bajt (BPB) osobno na PL, EN, kodzie, matematyce i JSON-ie narzędzi z `bench/data`
(do 1 MB na plik), średnia i SE po ziarnach. Separator dokumentów nie jest liczony.

## Uruchomienie na 4× RTX 5090

```sh
cd code/mini
# 1. tokenizacja tego samego tekstu (CPU, równolegle)
python run_queue.py prep arek_v8=/ścieżka/Arek/Slayer/slayer-v8-64k/tokenizer.json \
  kandydat=../out/super64xc.json base64=../out/base64.json \
  nest128=../out/nest256_128k.json uni64=../out/uni64.json
# 2. 5 tokenizerów × 3 ziarna = 15 przebiegów, po jednym na kartę
python run_queue.py train arek_v8 kandydat base64 nest128 uni64 --gpus 0,1,2,3 --seeds 0,1,2 -- --compile
# 3. tabela
python run_queue.py table arek_v8 kandydat base64 nest128 uni64
```

Przerwany przebieg można wznowić tą samą komendą: gotowe `runs/<nazwa>_s<ziarno>/result.json` są pomijane.

## Koszt (szacunek, nie pomiar)

~1,8·10¹⁷ FLOP na przebieg ≈ 40–50 min na jednej 5090 przy ~35% wykorzystania; 15 przebiegów na 4 kartach
≈ 3–4 h ściany. Wynajem ~0,5–0,8 $/h za kartę → ~8–13 $.

## Czego ten test NIE rozstrzyga

- **Rozmiaru słownika dla 4.2B i większych.** Przy 60M słownik 64K to ~half parametrów; większy słownik zawsze
  przegra. `nest128` jest tu tylko punktem dla #255, nie odpowiedzią na „64K czy 128K dla 4.2B”.
- **Tool callingu i rozumowania.** Model 60M ich nie robi; BPB na JSON-ie narzędzi to jedyny sygnał.
- BPB nie jest w pełni neutralny wobec tokenizera (arXiv 2611.04215), więc różnice < 2 SE traktujemy jako remis.
