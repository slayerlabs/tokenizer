# ChatOutEval dla Slayer of Tokenizers Leaderboard

Wynik ChatOutEval dla wszystkich 72 tokenizerów
[Slayer of Tokenizers Leaderboard](https://huggingface.co/spaces/SlayerLab/slayer-of-tokenizers-leaderboard)
(rewizja Space'a `dd45860d`) i dwóch spoza niej (`HIP-agent-128k`, `o200k`) w schemacie danych tablicy (v0.4),
w jednym pliku: `chatouteval-dd45860d.json`. Jak liczony jest ChatOutEval: [`../README.md`](../README.md).

## Co wziąć z pliku

Kolumna ma klucz **`chatouteval`**. Do `data/leaderboard.json` Space'a trafiają dwa wpisy, reszta pliku zostaje bez
zmian:

- `datasets[0]` na koniec listy `datasets`: nazwa „ChatOutEval · agent sessions”, źródło i rewizja narzędzia
  (`921dbba`), licencje zbiorów sesji, `text: true` i `experimental: true`;
- `cells.chatouteval` jako nowy klucz `cells`: dla każdego z 72 tokenizerów i dwóch spoza tablicy `value`
  (ChatOutEval), `ci` (przedział ufności 95%), `status` i `overlap`. Strona pokazuje komórkę tylko dla `id` z listy
  `tokenizers`, więc komórki `HIP-agent-128k` i `o200k` są niewidoczne, dopóki te tokenizery nie dostaną wiersza na
  tablicy.

`generated_by` opisuje pochodzenie pomiaru i do tablicy nie trafia.

Propozycja: benchmark **eksperymentalny**, nie oficjalny. Nie dopisywać go do `benchmark_sets` (`baseline`,
`expanded`): wtedy strona pokazuje go jako zwykły przełącznik, domyślnie wyłączony i poza oboma zestawami, a do
średniej wchodzi tylko po zaznaczeniu. Pole `experimental: true` oznacza go w danych; obecna strona tego pola nie
czyta, więc dopisek na stronie (np. „(experimental)” przy przełączniku) zostaje do decyzji opiekuna.

`status`: `lossy` (tokenizer nie oddaje dokładnie co najmniej jednej sesji), `own benchmark` (tokenizery autora
benchmarku, `grega-multi-v6.0c-64k` i `-128k`: przy zaznaczonym ChatOutEval nie mają miejsca w rankingu) albo `null`.
Po wklejeniu trzeba przeliczyć SHA-256 danych w `index.html` (`leaderboard-sha256`, strona go sprawdza) i w
`SHA256SUMS`.

## Pomiar

- Narzędzie: `GregA/chatouteval` @ `921dbba` (wpis benchmarku wskazuje tę rewizję). Pełny przebieg 72 tokenizerów
  trwał 2 h 24 min na 12 rdzeniach (`run --leaderboard-tokenizers`, każdy tokenizer pod `measured_revision`
  tablicy).
- Dwa wiersze z innego źródła (`--override`):
  - `tokenizers:polish_bpe_32k`: w datasecie `SlayerLab/tokenizers@14fb526e` tokenizer jest komórką tabeli parquet,
    nie plikiem. Ten sam plik (ten sam SHA-256, `3f1fc177…`) leży w
    `SlayerLab/slayer-scratch@8a273e6f:tokenizers/polish_bpe_32k.json`.
  - `indor-tokenizer-128k-v2`: `measured_revision` tablicy (`db607a6f`) nie istnieje już w repozytorium autora;
    zmierzony pod `revision` tablicy (`628712f9`). Czy to ten sam plik, nie da się sprawdzić.
- `bielik-1.5b-v3.0` i `bielik-11b-v2.6` (repozytoria FP8) mają w `tokenizer.json` obcinanie do 32 768 tokenów.
  Zmierzone ponownie z obcinaniem wyłączonym (poprawka w `921dbba`); dwa tokenizery kontrolne zmierzone przy tym
  ponownie dały komórki identyczne co do bitu, więc pozostałe 70 komórek jest takich, jakie daje `921dbba`.
- `lossy`: 11 tokenizerów nie oddaje dokładnie co najmniej jednej sesji. NFC (Qwen3.5-2B, slayer-v9.2-64k,
  TokenizerTest-32m-B) i normalizator Bielików oraz gemma-4 zmieniają 1–3 sesje Toolathlonu; tokenizatorex-2.2-32k
  zamienia nietypowe spacje i zmienia 9 sesji Exgentic i 54 Toolathlonu.
- Dwa tokenizery spoza tablicy, zmierzone osobno narzędziem @ `35b758b` (te same zbiory, formaty i losowanie
  przedziałów ufności); `HIP-tokenizer` zmierzony przy tym ponownie dał komórkę identyczną co do bitu:
  - `HIP-agent-128k`: `PiotrSty/HIP-agent-128k@54599220`, 128 000 tokenów (na tablicy klasa 128K);
  - `o200k`: tokenizer GPT-4o (o200k_base), plik `tokenizer.json` z `openai/gpt-oss-20b@6cee5e81`, 200 019 tokenów
    (na tablicy klasa „poza”). Na wszystkich mierzonych tekstach daje te same tokeny co `tiktoken` o200k_base;
    dodatkowe tokeny specjalne gpt-oss nie mają znaczenia, bo znaczniki czatu w tekście są kodowane jako zwykły tekst.
- `overlap` jest wszędzie `false`: narzędzie nie zna źródeł treningowych tokenizerów. Zbiory sesji (Exgentic,
  Toolathlon) nie są źródłem korpusu tokenizerów GregA.

## Wyniki

ChatOutEval: średnia trzech formatów czatu (Slayer, LFM2, LFM3), w każdym BPT z wagą 0,4 dla definicji narzędzi
i 0,6 dla reszty sesji; więcej = lepiej. Wartości cząstkowe (formaty, definicje narzędzi i reszta, zbiory) daje
`run` w `results/NAZWA/RESULTS.md` i `results.json`. `#`: miejsce wśród 72 tokenizerów tablicy; tokenizery spoza
tablicy stoją w miejscu wynikającym z wartości, bez numeru.

| # | tokenizer (`id`) | klasa | ChatOutEval | 95% PU | uwagi |
|---:|---|---|---:|---|---|
| 1 | `CILLM-Splot-Multi-256K` | 256K | 5,502 | 5,391–5,611 |  |
| 2 | `slayer-tokenizer-v10-256k-pathpiece` | 256K | 5,081 | 5,009–5,146 |  |
| 3 | `grega-multi-v6.0c-128k` | 128K | 4,935 | 4,852–5,012 | własny benchmark |
| 4 | `pOnczek-early-128k` | 128K | 4,924 | 4,853–4,990 |  |
| 5 | `pOnczek-v3-128k` | 128K | 4,886 | 4,817–4,951 |  |
| 6 | `pOnczek-v4-128k` | 128K | 4,830 | 4,757–4,897 |  |
| 7 | `pOnczek-96k` | poza | 4,795 | 4,725–4,860 |  |
| 8 | `slayer-tokenizer-v10-128k-pathpiece` | 128K | 4,781 | 4,711–4,843 |  |
| 9 | `slayer-tokenizer-v9.1-128k` | 128K | 4,696 | 4,634–4,752 |  |
| 10 | `indor-tokenizer-128k-v2.4c` | 128K | 4,596 | 4,529–4,658 |  |
| 11 | `grega-multi-v6.0c-64k` | 64K | 4,569 | 4,491–4,641 | własny benchmark |
| 12 | `pOnczek-v1-64k` | 64K | 4,567 | 4,499–4,631 |  |
| 13 | `pOnczek-v2-64k` | 64K | 4,532 | 4,468–4,591 |  |
| 14 | `pOnczek-v3-64k` | 64K | 4,504 | 4,437–4,566 |  |
| 15 | `ania-tok200k` | poza | 4,488 | 4,393–4,573 |  |
| 16 | `ania-tok160k` | poza | 4,420 | 4,328–4,504 |  |
| 17 | `indor-tokenizer-128k-v2` | 128K | 4,386 | 4,321–4,445 |  |
| 18 | `slayer-tokenizer-v11.1-128k-pathpiece` | 128K | 4,382 | 4,318–4,447 |  |
| 19 | `slayer-tokenizer-v9.2-64k` | 64K | 4,374 | 4,312–4,432 | lossy |
| 20 | `slayer-tokenizer-v9.1-64k` | 64K | 4,359 | 4,297–4,416 |  |
| 21 | `ania-tok128k` | 128K | 4,339 | 4,249–4,422 |  |
| 22 | `indor-tokenizer-64k-v2.4c` | 64K | 4,327 | 4,262–4,386 |  |
| 23 | `slayer-tokenizer-v11.1-128k-bpe` | 128K | 4,295 | 4,232–4,355 |  |
| 24 | `slayer-tokenizer-v11.1-96k-pathpiece` | poza | 4,253 | 4,190–4,315 |  |
| 25 | `HIP-tokenizer` | 256K | 4,210 | 4,134–4,277 |  |
| 26 | `slayer-tokenizer-v11.1-96k-bpe` | poza | 4,171 | 4,110–4,229 |  |
| 27 | `HIP-BEAT-256k` | 256K | 4,138 | 4,062–4,204 |  |
| 28 | `slayer-tokenizer-superbpe-256k` | 256K | 4,112 | 4,039–4,176 |  |
| 29 | `pOnczek-v3-32k` | 32K | 4,075 | 4,012–4,132 |  |
| 30 | `ania-tok64k` | 64K | 4,057 | 3,975–4,131 |  |
| 31 | `slayer-tokenizer-v11.1-64k-pathpiece` | 64K | 4,055 | 3,992–4,116 |  |
| — | `HIP-agent-128k` | 128K | 4,035 | 3,945–4,117 | spoza tablicy |
| 32 | `aciciapla-pl-en-code-128k` | 128K | 4,024 | 3,939–4,100 |  |
| 33 | `slayer-tokenizer-v10-32k-pathpiece` | 32K | 4,023 | 3,962–4,082 |  |
| 34 | `slayer-tokenizer-v11.1-64k-bpe` | 64K | 3,974 | 3,914–4,033 |  |
| 35 | `HIP-tokenizer-128k` | 128K | 3,921 | 3,847–3,986 |  |
| 36 | `slayer-tokenizer-superbpe-128k` | 128K | 3,831 | 3,758–3,892 |  |
| — | `o200k` | poza | 3,758 | 3,714–3,799 | spoza tablicy |
| 37 | `LFM3-1.7B` | 128K | 3,680 | 3,638–3,720 |  |
| 38 | `aciciapla-pl-en-code-64k` | 64K | 3,678 | 3,602–3,746 |  |
| 39 | `slayer-v8-64k` | 64K | 3,666 | 3,611–3,717 |  |
| 40 | `Qwen3.5-2B` | 256K | 3,517 | 3,460–3,569 | lossy |
| 41 | `tokenizers:GollemTokenizer-49152` | poza | 3,441 | 3,393–3,487 |  |
| 42 | `aciciapla-pl-en-code-128k-ns` | 128K | 3,400 | 3,343–3,451 |  |
| 43 | `gemma-4-E2B-it` | 256K | 3,349 | 3,298–3,396 | lossy |
| 44 | `slayer-tokenizer-superbpe-64k` | 64K | 3,314 | 3,241–3,379 |  |
| 45 | `HIP-BEAT` | 128K | 3,272 | 3,200–3,335 |  |
| 46 | `aciciapla-pl-en-code-64k-ns` | 64K | 3,237 | 3,181–3,287 |  |
| 47 | `CILLM-Splot-Multi-128K` | 128K | 3,175 | 3,130–3,217 |  |
| 48 | `Slayer139-1.01` | poza | 3,126 | 3,074–3,172 |  |
| 49 | `bielik-11b-v3.2` | 32K | 3,111 | 3,062–3,154 | lossy |
| 50 | `bielik-7b-v0.1` | 32K | 3,101 | 3,054–3,145 | lossy |
| 51 | `bielik-11b-v2.3` | 32K | 3,101 | 3,054–3,145 | lossy |
| 52 | `bielik-11b-v2.6` | 32K | 3,101 | 3,054–3,145 | lossy |
| 53 | `bielik-one-11b-v3.0-r1` | 32K | 3,101 | 3,054–3,145 | lossy |
| 54 | `Slayer1B-1.10-Instruct-08.12` | 32K | 2,984 | 2,936–3,028 |  |
| 55 | `pollock-mini-lm-125m` | poza | 2,933 | 2,887–2,974 |  |
| 56 | `slayer-tokenizer-superbpe-32k` | 32K | 2,911 | 2,848–2,973 |  |
| 57 | `Slayer149-balanced` | poza | 2,799 | 2,751–2,842 |  |
| 58 | `dynaword-128k-g220mb-l50mb` | 128K | 2,640 | 2,606–2,670 |  |
| 59 | `dynaword-128k-g500mb-l50mb` | 128K | 2,590 | 2,556–2,622 |  |
| 60 | `dynaword-128k-gfull-l50mb` | 128K | 2,503 | 2,467–2,536 |  |
| 61 | `CILLM-Splot-PL-128K` | 128K | 2,452 | 2,418–2,485 |  |
| 62 | `dynaword-64k-220mb` | 64K | 2,384 | 2,351–2,413 |  |
| 63 | `pollock-2.0-polishdynaword-150m` | poza | 2,383 | 2,349–2,413 |  |
| 64 | `GoLLeM-45M-PL` | 32K | 2,258 | 2,228–2,284 |  |
| 65 | `dynaword-32k-220mb` | 32K | 2,166 | 2,138–2,191 |  |
| 66 | `tokenizers:polish_bpe_32k` | 32K | 2,102 | 2,077–2,126 |  |
| 67 | `dynaword-32k` | 32K | 2,076 | 2,052–2,099 |  |
| 68 | `GoLLeM-110M-PL-v2` | 32K | 2,076 | 2,052–2,099 |  |
| 69 | `polish-gpt2-medium` | poza | 2,040 | 2,008–2,072 |  |
| 70 | `tokenizatorex-2.2-32k` | 32K | 1,990 | 1,960–2,022 | lossy |
| 71 | `bielik-1.5b-v3.0` | 32K | 1,978 | 1,945–2,010 | lossy |
| 72 | `TokenizerTest-32m-B` | 32K | 1,832 | 1,804–1,860 | lossy |
