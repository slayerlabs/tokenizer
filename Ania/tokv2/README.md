# tokv2: przycinanie słownika zamiast zwykłego BPE (64K, PL/EN/kod)

Eksperyment: czy słownik 64K zbudowany przez **przycinanie** daje lepszy model niż zwykłe BPE.
Wynik: **w kodzie tak, w polskim, angielskim i matematyce nie** (niżej liczby).
Do modelu polecamy na dziś Slayer v9.2 Arka; te pliki są po to, żeby wynik dało się sprawdzić i rozwinąć.
Co zrobić, żeby z eksperymentu powstał dobry tokenizer: [PROPOZYCJE.md](PROPOZYCJE.md).

## Metoda

Zwykłe BPE skleja najczęstsze pary, aż słownik ma 64K pozycji, a tekst koduje, powtarzając te sklejenia po kolei. W słowniku zostają tokeny pośrednie, potrzebne tylko do budowy dłuższych. Usunąć ich się nie da, bo kodowanie by się zerwało.

Tu słownik powstaje w trzech krokach (ten sam kierunek co `kurcontko/tokenizer-128k-pl-en-kod-v2`):

1. **Kandydaci:** BPE buduje za duży słownik, ok. 256K (160K tokenów w obrębie słów + 96K tokenów wielowyrazowych w obrębie linii, maks. 32 B).
2. **Kodowanie najmniejszą liczbą tokenów:** dla każdego kawałka tekstu wybierany jest podział z najmniejszą liczbą tokenów (plik w formacie Unigram, wyniki tokenów prawie równe). Takie kodowanie nie potrzebuje tokenów pośrednich.
3. **Przycinanie:** korpus jest kodowany, liczy się użycia każdego tokenu, 20% najrzadszych wypada. Powtarzane do 65 280 tokenów. Zawsze zostają: 256 bajtów, liczby 0–999 i pojedyncze znaki Unicode.

Podział tekstu przed BPE (regex, bez normalizacji Unicode): nowe linie osobno, cyfry w grupach po 3 od prawej, tokeny wielowyrazowe tylko w obrębie linii:

```
[^\S\r\n]{0,16}[\r\n]{1,16}|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|(?:[^\s\p{N}]+| (?=[^\s\p{N}]))+|[^\S\r\n]{1,16}(?!\S)|[^\S\r\n]{1,16}
```

256 tokenów specjalnych na ID 65 280–65 535, takie same jak w Slayer v8/v9 (19 nazwanych: czat, FIM, think, wywołania narzędzi, untrusted; 237 wolnych).

## Pliki (`final/`)

Format biblioteki Hugging Face `tokenizers`; sumy w `final/SHA256SUMS`.

| plik | co to | test modelu |
|---|---|---|
| `F0-cl.json` | kontrola: zwykłe BPE, te same dane i regex | tak |
| `F1-cl.json` | przycinanie; użycia liczone na korpusie z ok. 64% angielskiego | tak |
| `F2-kur40dr.json` | jak F1, regex jak w kurcontko (krótkie liczby w kawałku, maks. 40 B), liczba nigdy nie jest cięta w środku | 2 ziarna |
| `F3-clT.json` | ten sam zestaw kandydatów co F1; użycia liczone na korpusie z ok. 41% polskiego | nie |

```python
from tokenizers import Tokenizer
tk = Tokenizer.from_file("final/F3-clT.json")
tk.encode_special_tokens = True   # "<|im_start|>" w tekście zostaje zwykłym tekstem
ids = tk.encode("Zażółć gęślą jaźń", add_special_tokens=False).ids
```

## Dane

PL: FineWeb-2, FineWeb2-HQ, FinePDFs-edu, Wikipedia, polish-dynaword. EN: FineWeb-Edu, Wikipedia, Project Gutenberg, peS2o. Kod: Stack v2 edu, github-code-clean. Matematyka: FineMath, arXiv. Agent: Nemotron-Agentic, Toucan, APIGen, Glaive (też PL).
Kandydaci (krok 1) powstali na miksie z ok. 42% kodu i 15% angielskiego. Proporcje korpusów różnią się od zamierzonych przez błąd próbkowania; liczby wyżej to proporcje rzeczywiste.

## Wyniki

**Kompresja** (bajty tekstu na token, więcej = krótsze sekwencje). Teksty opublikowane po 1.12.2026, których nie ma w danych żadnego tokenizera: stenogramy Sejmu, akty Dziennika Ustaw, nowe hasła Wikipedii, Math StackExchange, nowe repozytoria GitHub, schematy narzędzi MCP.

| tokenizer | PL | EN | kod | matematyka | agent |
|---|---:|---:|---:|---:|---:|
| Slayer v9.2 | 4,97 | 5,08 | 3,52 | 4,21 | 4,23 |
| pOnczek v3 | 5,04 | 5,10 | 3,53 | 4,13 | 3,98 |
| F0 (zwykłe BPE) | 4,89 | 4,93 | 3,53 | 3,98 | 4,25 |
| F1 | 4,43 | 5,60 | 3,31 | 4,40 | 4,33 |
| F3 | **5,20** | 5,11 | 3,44 | 4,08 | 4,39 |

**Model.** Przepis z testu tokenizerów Slayera: 52M parametrów, te same bajty tekstu dla każdego tokenizera, bity na bajt na odłożonej walidacji (mniej = lepiej). Różnica względem Slayer v9.2 (8 ziaren):

| tokenizer | ziarna | PL | EN | kod | matematyka | agent |
|---|---:|---:|---:|---:|---:|---:|
| F0 (zwykłe BPE) | 3 | +0,4% | +0,6% | +5,9% | +1,3% | +4,2% |
| F1 | 3 | +1,3% | +1,8% | **−5,3%** | +2,4% | +1,7% |
| F2 | 2 | +1,6% | +2,1% | **−4,5%** | +3,2% | +2,4% |

F1 w kodzie jest lepszy od v9.2 i o ok. 10% od zwykłego BPE na tych samych danych (istotne po poprawce Holma). Pozostałe różnice są przy 3 ziarnach nierozstrzygnięte, ale kierunek na niekorzyść F1 w PL, EN i matematyce powtarza się w każdym ziarnie.

## Co nas zaskoczyło

1. **Przycinanie idzie dokładnie za proporcjami korpusu, na którym liczy się użycia.** Ten sam zestaw kandydatów: przy 64% angielskiego angielski +13,6%, polski −9,4% kompresji wobec zwykłego BPE (F1); przy 41% polskiego polski +6,2% (F3). Kierunek zgadza się we wszystkich pięciu domenach.
2. **Lepsza kompresja nie dała lepszego modelu.** F1 kompresuje angielski o 13,6% lepiej niż F0, a model po angielsku ma trochę gorszy.
3. **Zwykłe BPE na naszych danych (F0) też przegrywa z v9.2**, więc część różnicy to dane i regex, nie metoda.

## Znane wady

- **Samotna spacja przed liczbą:** ` w 1999 roku` → `·w|·|1|999|·roku`; ok. 2% tokenów PL na same spacje (v9.2: 0,13%). Dotyczy wszystkich plików.
- **Brak kopii tekstu w NFD** (rozłożone polskie znaki z macOS i PDF-ów) w danych; taki tekst kosztuje więcej tokenów.
- **llama.cpp:** zgodność token w token sprawdzona na tokenizerach tego samego typu z małej próby (z łatką), nie na tych plikach.
- To samo słowo jest częściej cięte różnie w różnych miejscach: 3,6% wystąpień (zwykłe BPE: 2,0%).
- Kodowanie ok. 1,8× wolniejsze niż BPE.
