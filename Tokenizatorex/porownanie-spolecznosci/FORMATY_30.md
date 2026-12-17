# Formaty 30 niezmierzonych tokenizerów — opis przed czytnikiem

Wszystkie 30 plików to **byte-level BPE** (baza 256 bajtów UTF-8, lista sklejeń
w kolejności rang). Nie ma tu Unigram ani innego modelu. Różnią się zapisem
słownika/sklejeń i pre-tokenizacją. Dla żadnego z 30 nie ma numeru PR
(`zrodla.json`: `pr: null`, rola „folder w main”), więc opis pre-tokenizacji
pochodzi wyłącznie z pól samego pliku — nigdzie nie było README z PR do czytania.

Wspólna konwencja byte-level: bajt `b` zapisany jest jednym znakiem ze 256-znakowego
alfabetu GPT-2 (`bajty -> chr`, ta sama mapa co `B2C` w `skrypty/pomiar.py`:
np. bajt 0 = `Ā`, bajt 32 (spacja) = `Ġ`, bajt 197 = `Å`).
Token = ciąg tych znaków; decode = zamiana znaków na bajty i dekodowanie UTF-8.

## Rodziny zapisu

### A. Arek (17 plików): `meta` + `model{vocab, merges}` jak w bibliotece, ale bez reszty schematu

Klucze: `meta`, `model{type:"BPE", vocab, merges}`. `vocab` to mapa
byte-level-znak(‑i) → id (256 znaków bazowych, potem tokeny sklejeń);
`merges` to lista **napisów** `"A B"` (para tokenów byte-level rozdzielona spacją).
Dlaczego biblioteka `tokenizers` odrzuca plik: brak pól `normalizer`,
`pre_tokenizer`, `decoder` itd. (błąd przy linii 2). Zweryfikowano na wszystkich
plikach rodziny: każde sklejenie dzieli się na dokładnie 2 części po spacji,
a ich konkatenacja jest tokenem ze słownika o id `256 + ranga`.

Pre-tokenizacja z `meta`:
- `regex_pretok: " ?[^\W\d]+| ?\d+| ?[^\s\w]+|\s+"` — warianty `fast`
  i v1 (32000 v1, 64000 v1, lektury-fast 512–15000).
- warianty v2 (32000, 64000, 115200, 128000, 256000, 512000):
  `pretok: "cl100k regex (z GPT-4) + pełne runy cyfr (\p{N}+)"` — **to opis słowny,
  nie gotowy regex**. W czytniku przyjęto standardowy regex cl100k
  (`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`)
  z zamienionym `\p{N}{1,3}` na `\p{N}+`; to jest założenie, oznaczone w raporcie.
- lektury-naive (2048, 1024, 512): brak pola regex przy `variant: "naive-kurs"`
  — przyjęto brak pre-tokenizacji (cały tekst jako jedna sekwencja).

### B. maciej (5 plików): format `slayerlabs-bpe` v1

Klucze: `format`, `format_version`, `pattern_name`, `pattern`, `vocab_size`,
`n_merges`, `special_tokens`, `meta`, `merges`, `vocab`.
`merges` = listy `[id_a, id_b]` (id wynikowego nie podano: `256 + ranga`);
`vocab` = mapa id (jako napis) → znak byte-level (0..`vocab_size-2`);
`special_tokens` = `{"<|endoftext|>": vocab_size-1}` (poza `vocab`).
Pre-tokenizacja = pole `pattern`:
- `pl` (8k, 16k, 32k-pl, 64k): ` ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
- `gpt2` (32k-gpt2): `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`

### C. ola (4 pliki): `merges` trójkowe + słownik id → `{bytes, text}`

Klucze: `model` (napis, nie obiekt — stąd błąd biblioteki),
`opis`, `vocab_size`, `n_base_bytes`, `n_merges`, `merges`, `vocab`, `training`
(+ pola dodatkowe niżej). `merges` = `[id_a, id_b, id_nowy]`;
`vocab[id] = {"bytes": [...], "text": "..."}` — bajty tokenu podane wprost.

- `diverse_tokenizer` (512), `quo_vadis_tokenizer` (512),
  `quo_vadis_tokenizer_4k` (4096): brak pola pre-tokenizacji i normalizacji
  — przyjęto brak pre-tokenizacji. Sklejenia zawierają tokeny ze spacją na końcu
  (np. `[97, 32]` = „a ”), co jest zgodne z treningiem na całym tekście.
- `polish_bpe_8k` (8000): `pretokenizer_regex` =
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\n+|[^\S\n]+`,
  `normalization: "NFC"`, 5 tokenów specjalnych
  (`<|endoftext|> <|pad|> <|unk|> <|im_start|> <|im_end|>`) o id 256–260
  **w słowniku** (ich `bytes` to dosłowne bajty tych napisów);
  sklejenia zaczynają się od id 261.

### D. Jakub K. (1 plik): tylko `merges`

Jeden klucz `merges`: 1000 trójek `[id_a, id_b, id_nowy]` od id 256.
Brak słownika, `vocab_size` i pre-tokenizacji w pliku; słownik odtworzono
z sklejeń (256 + 1000 = **1256**). Przyjęto brak pre-tokenizacji (sklejenia
ze spacją na końcu, np. `[44, 32]`).

### E. KasiaMP `tokenizer z boilerplate` (1 plik)

Klucze: `dataset`, `typ_tokenizera`, `liczba_*`, `rozmiar_slownika` (2256),
`przykladowy_tekst`, `tokeny_id`, `tokeny_czytelne`, `liczba_tokenow`,
`znaki_na_token`, `reguly_merge`, `vocab`.
Słownik z sklejeń 2000 trójek od id 256; klucz `vocab` (id → tekst) jest
stratny dla tokenów niebędących poprawnym UTF-8 (129 wartości to znak zastępczy),
więc go nie użyto — bajty odtworzono ze sklejeń.
Brak pre-tokenizacji; **dowód z pliku**: przykładowy tekst i jego tokenizacja
podana przez autorkę zawierają tokeny ze spacją na końcu/spacje wewnątrz
(`"ta "`, `", a "`), czyli kodowanie całego tekstu bez podziału na słowa.
Ten przykład jest testem zgodności czytnika (`tests/test_czytnik_wlasny.py`).

### F. patryk (1 plik): `token_to_id`/`id_to_token` byte-level + `merges`

Klucze: `vocab_size` (16000), `eos_token`, `token_to_id`, `id_to_token`, `merges`.
Sklejenia trójkowe od id **257**; id 256 to `<|endoftext|>` w `token_to_id`
(żadne sklejenie nie odwołuje się do 256 — sprawdzono). Brak pre-tokenizacji
w pliku — przyjęto brak.

### G. ppuzio v1-ogniem-10k (1 plik)

Klucze: `type:"byte_bpe"`, `version`, `vocab_size` (10000), `base_vocab_size`,
`eos_token` (napis bez id), `training_corpus`, `merges`.
Sklejenia trójkowe od id 256 (9744 = 10000 − 256). Brak słownika i
pre-tokenizacji — przyjęto brak pre-tokenizacji.

## Tabela 30 plików

| plik (id w `tokenizery/`) | autor | słownik | sklejeń | pre-tokenizacja wg pliku | specjalne |
|---|---|---:|---:|---|---|
| Arek__32000__slayer-v1 | Arek | 32000 | 31744 | regex ` ?[^\W\d]+\| ?\d+\| ?[^\s\w]+\|\s+` | — |
| Arek__32000__slayer-v2 | Arek | 32000 | 31744 | „cl100k + pełne runy cyfr” (opis słowny) | — |
| Arek__64000__slayer-v1 | Arek | 64000 | 63744 | regex jw. (v1) | — |
| Arek__64000__slayer-v2 | Arek | 64000 | 63744 | „cl100k + pełne runy cyfr” | — |
| Arek__115200__slayer-v2 | Arek | 115200 | 114944 | „cl100k + pełne runy cyfr” | — |
| Arek__128000__slayer-v2 | Arek | 128000 | 127744 | „cl100k + pełne runy cyfr” | — |
| Arek__256000__slayer-v2 | Arek | 256000 | 255744 | „cl100k + pełne runy cyfr” | — |
| Arek__512000__slayer-v2 | Arek | 512000 | 511744 | „cl100k + pełne runy cyfr” | — |
| Arek__15000__lektury-fast | Arek | 15000 | 14744 | regex jw. (v1) | — |
| Arek__8192__lektury-fast | Arek | 8192 | 7936 | regex jw. (v1) | — |
| Arek__4096__lektury-fast | Arek | 4096 | 3840 | regex jw. (v1) | — |
| Arek__2048__lektury-fast | Arek | 2048 | 1792 | regex jw. (v1) | — |
| Arek__2048__lektury-naive | Arek | 2048 | 1792 | brak | — |
| Arek__1024__lektury-fast | Arek | 1024 | 768 | regex jw. (v1) | — |
| Arek__1024__lektury-naive | Arek | 1024 | 768 | brak | — |
| Arek__512__lektury-fast | Arek | 512 | 256 | regex jw. (v1) | — |
| Arek__512__lektury-naive | Arek | 512 | 256 | brak | — |
| JakubK__tokenizer_merges | Jakub K. | 1256\* | 1000 | brak | — |
| KasiaMP__wyniki__tokenizer_z_boilerplate | KasiaMP | 2256 | 2000 | brak (potwierdza przykład w pliku) | — |
| maciej__tokenizers__hplt-pl-8k-pl | maciej | 8000 | 7743 | pattern `pl` | `<\|endoftext\|>` = 7999 |
| maciej__tokenizers__hplt-pl-16k-pl | maciej | 16000 | 15743 | pattern `pl` | `<\|endoftext\|>` = 15999 |
| maciej__tokenizers__hplt-pl-32k-gpt2 | maciej | 32000 | 31743 | pattern `gpt2` | `<\|endoftext\|>` = 31999 |
| maciej__tokenizers__hplt-pl-32k-pl | maciej | 32000 | 31743 | pattern `pl` | `<\|endoftext\|>` = 31999 |
| maciej__tokenizers__hplt-pl-64k-pl | maciej | 64000 | 63743 | pattern `pl` | `<\|endoftext\|>` = 63999 |
| ola__diverse_tokenizer | ola | 512 | 256 | brak | — |
| ola__polish_bpe_8k | ola | 8000 | 7739 | `pretokenizer_regex` GPT-2 + NFC | 5 spec. o id 256–260 |
| ola__quo_vadis_tokenizer | ola | 512 | 256 | brak | — |
| ola__quo_vadis_tokenizer_4k | ola | 4096 | 3840 | brak | — |
| patryk__polish_bpe_vocab | patryk | 16000 | 15743 | brak | `<\|endoftext\|>` = 256 |
| ppuzio__tokenizers__v1-ogniem-10k | ppuzio | 10000 | 9744 | brak | `eos_token` bez id |

\* odtworzony z liczby sklejeń (plik nie podaje rozmiaru słownika).

Uwaga do wszystkich rodzin bez pola pre-tokenizacji: „brak” znaczy, że plik
takiego pola nie zawiera. Przyjęcie „cały tekst” jest wnioskiem ze sklejeń
(tokeny kończące się spacją) i — w przypadku KasiaMP — z podanego przykładu;
dla pozostałych pozostaje założeniem opisanym w `RAPORT_30.md`.
