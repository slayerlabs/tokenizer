"""Składa RAPORT_HF_HIPEK.md, RAPORT_HF_HIPEK_EN.md i SZKICE_ODPOWIEDZI_13_12.md.

  python -I skrypty/raport_hf.py

Źródła liczb: wyniki_hf.json (8 HF PiotrSty), wyniki.json + wyniki_30.json
(97 wpisów wcześniejszych, w tym duplikat HF pOnczek-v3-128k), wyniki_grega_nfc.json,
zrodla_hf.json. Miejsca w grupach słownika liczone jak w tabele.py wśród
wszystkich wpisów poza duplikatem pOnczek-v3-128k-HF (ten sam plik = ten sam
wynik, w RAPORT.md był wyłączany z tabel). Szkice: tylko zmierzone fakty.
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

W = {}
for fn in ("wyniki.json", "wyniki_30.json", "wyniki_hf.json"):
    W.update(json.load(open(os.path.join(ROOT, fn), encoding="utf-8"))["tokenizery"])
HF = json.load(open(os.path.join(ROOT, "wyniki_hf.json"), encoding="utf-8"))["tokenizery"]
META_HF = json.load(open(os.path.join(ROOT, "wyniki_hf.json"), encoding="utf-8"))["meta"]
ZRODLA_HF = json.load(open(os.path.join(ROOT, "zrodla_hf.json"), encoding="utf-8"))
GREGA = json.load(open(os.path.join(ROOT, "wyniki_grega_nfc.json"), encoding="utf-8"))
MAN = json.load(open(os.path.join(ROOT, "teksty.json"), encoding="utf-8"))

DYN9 = [k for k, v in MAN.items() if k.startswith("PL_dynaword_") and v["zestaw"] == "glowny"]
GLOWNY = DYN9 + ["PL_sib200", "EN_sib200", "KOD_python", "KOD_c"]
POOL = {t: v for t, v in W.items() if t != "pOnczek-v3-128k-HF"}


def agg(t, keys):
    return sum(t["korpusy"][k]["bajty"] for k in keys) / sum(t["korpusy"][k]["tokeny"] for k in keys)


def row(tid):
    t = W[tid]
    k = t["korpusy"]
    docs = sum(k[c]["dokumenty"] for c in GLOWNY)
    rt = sum(k[c]["roundtrip_dokladny"] for c in GLOWNY)
    rtn = sum(k[c]["roundtrip_po_nfc"] for c in GLOWNY)
    lost = 1 - sum(k[c]["bajty_po_decode"] for c in GLOWNY) / sum(k[c]["bajty"] for c in GLOWNY)
    byt = sum(k[c]["tokeny_bajty"] + k[c]["tokeny_unk"] for c in GLOWNY) / sum(k[c]["tokeny"] for c in GLOWNY)
    return {
        "id": tid, "V": t["slownik"]["rozmiar"], "model": t["slownik"]["model"],
        "norm": t["slownik"]["normalizacja"], "spec": t["slownik"]["tokeny_specjalne"],
        "pl9": agg(t, DYN9), "plsib": k["PL_sib200"]["bajty_na_token"], "en": k["EN_sib200"]["bajty_na_token"],
        "py": k["KOD_python"]["bajty_na_token"], "c": k["KOD_c"]["bajty_na_token"],
        "bzp": k["BZP_800"]["bajty_na_token"] if "BZP_800" in k else None,
        "bzp_rt": (k["BZP_800"]["roundtrip_dokladny"], k["BZP_800"]["dokumenty"]) if "BZP_800" in k else None,
        "rt": rt / docs, "rtn": rtn / docs, "lost": lost, "byt": byt,
        "cyf": t["cyfry"]["losowe_3000"]["cyfr_na_token"], "nfd": t["nfd"]["stosunek_nfd"] - 1,
        "parytet": k["PL_sib200"]["tokeny"] / k["EN_sib200"]["tokeny"],
        "tb256": t.get("tokeny_bajtowe_256"),
    }


ROWS = {tid: row(tid) for tid in W}


def grupa(v):
    return "<=32k" if v <= 33000 else ("64k" if v <= 70000 else "96k+")


def miejsce(tid):
    """(miejsce wg PL dynaword w grupie, rozmiar grupy) wśród POOL (bez duplikatu HF)."""
    g = grupa(ROWS[tid]["V"])
    peers = sorted((r for r in ROWS.values() if grupa(r["V"]) == g and r["id"] in POOL),
                   key=lambda r: -r["pl9"])
    return [r["id"] for r in peers].index(tid) + 1, len(peers)


def f_pl(x, n=2):
    return ("%.*f" % (n, x)).replace(".", ",")


def f_en(x, n=2):
    return "%.*f" % (n, x)


def f(x, n, lang):
    return f_pl(x, n) if lang == "pl" else f_en(x, n)


def liczba(v, lang):
    s = "{:,}".format(v)
    return s.replace(",", " ") if lang == "pl" else s


def v(tid, col, n=2, lang="pl"):
    return f(ROWS[tid][col], n, lang)


def pct(tid, col, n=1, lang="pl"):
    return f(100 * ROWS[tid][col], n, lang) + "%"


HF_IDS = list(HF.keys())


def tabela(lang):
    if lang == "pl":
        head = ["| miejsce | tokenizer | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    else:
        head = ["| place | tokenizer | vocab | PL dynaword (9) | PL FLORES | EN FLORES | Python code | C code | BZP |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    out = []
    for g in ("<=32k", "64k", "96k+"):
        ids = [t for t in HF_IDS if grupa(ROWS[t]["V"]) == g]
        ids.sort(key=lambda t: -ROWS[t]["pl9"])
        for tid in ids:
            r, n = miejsce(tid)
            cells = []
            for col in ("pl9", "plsib", "en", "py", "c", "bzp"):
                x = ROWS[tid][col]
                cells.append("–" if x is None else f(x, 2, lang))
            out.append("| %d/%d | %s | %s | %s |" % (r, n, tid, liczba(ROWS[tid]["V"], lang), " | ".join(cells)))
    return "\n".join(head + out)


def tabela_tech(lang):
    if lang == "pl":
        head = ["| tokenizer | model | normalizacja | tokeny spec. | round-trip dokładny | po NFC | bajty zgub./zmien. | tokeny-bajty | cyfr/token | kara NFD | tokeny PL/EN | tokeny bajtowe ByteLevel (z 256) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    else:
        head = ["| tokenizer | model | normalizer | special tok. | exact round-trip | vs NFC | bytes lost/changed | raw-byte tok. | digits/token | NFD penalty | PL/EN tokens | ByteLevel byte tokens (of 256) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    out = []
    for tid in sorted(HF_IDS, key=lambda t: (grupa(ROWS[t]["V"]) != "<=32k", grupa(ROWS[t]["V"]) != "64k", -ROWS[t]["pl9"])):
        r = ROWS[tid]
        tb = r["tb256"]
        s256 = ("%d/256" % tb["obecne_jako_pojedyncze"]) if tb else "–"
        norm = r["norm"] if lang == "pl" else ("none" if r["norm"] == "brak" else r["norm"])
        out.append("| %s | %s | %s | %d | %s%% | %s%% | %s%% | %s%% | %s | %s%s%% | %s | %s |" % (
            tid, {"Unigram": "Unigram/PathPiece"}.get(r["model"], r["model"]), norm, r["spec"],
            f(100 * r["rt"], 1, lang), f(100 * r["rtn"], 1, lang), f(100 * r["lost"], 2, lang),
            f(100 * r["byt"], 2, lang), f(r["cyf"], 2, lang),
            ("+" if r["nfd"] >= 0 else ""), f(100 * r["nfd"], 1, lang), f(r["parytet"], 3, lang), s256))
    return "\n".join(head + out)


def tabela_cyfr(lang):
    if lang == "pl":
        head = ["| tokenizer | 2024 | 1234567 | 1234567890 | 1 234 567,89 zł | 2024-01-19 | rok 1900–2099 | losowe 4/7/10/12 cyfr (śr. tokenów) |",
                "|---|---|---|---|---|---|---|---|"]
    else:
        head = ["| tokenizer | 2024 | 1234567 | 1234567890 | 1 234 567,89 zł | 2024-01-19 | years 1900–2099 | random 4/7/10/12 digits (mean tokens) |",
                "|---|---|---|---|---|---|---|---|"]
    out = []
    for tid in HF_IDS:
        t = W[tid]
        p = t["cyfry"]["proby"]
        y = t["cyfry"]["lata_1900_2099"]

        def s(k):
            return "`" + "¦".join((x or "␣").replace(" ", "␣") for x in p[k]) + "`"

        L = t["cyfry"]["losowe_3000"]["srednio_tokenow_wg_dlugosci"]
        out.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            tid, s("liczba_4"), s("liczba_7"), s("liczba_10"), s("kwota"), s("data_iso"),
            ("%d" % y["min"]) if y["min"] == y["max"] else "%d–%d" % (y["min"], y["max"]),
            " / ".join(f(L[k], 2, lang) for k in ("4", "7", "10", "12"))))
    return "\n".join(head + out)


def tabela_stary_nowy(lang):
    ids = ["Hipek-128k", "slayer-tokenizer-superbpe-128k", "HIP-tokenizer-128k", "HIP-BEAT",
           "Hipek-200k", "Hipek-256k", "slayer-tokenizer-superbpe-256k", "HIP-tokenizer", "HIP-BEAT-256k"]
    if lang == "pl":
        head = ["| tokenizer | plik / źródło | słownik | PL dynaword (9) | PL FLORES | EN FLORES | round-trip dokładny | bajty zgub./zmien. | kara NFD |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    else:
        head = ["| tokenizer | file / source | vocab | PL dynaword (9) | PL FLORES | EN FLORES | exact round-trip | bytes lost/changed | NFD penalty |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    out = []
    for tid in ids:
        r = ROWS[tid]
        zrod = "stary PiotrS/Hipek" if tid.startswith("Hipek-") else "HF PiotrSty"
        if lang == "en" and zrod.startswith("stary"):
            zrod = "old PiotrS/Hipek"
        out.append("| %s | %s | %s | %s | %s | %s | %s%% | %s%% | %s%s%% |" % (
            tid, zrod, liczba(r["V"], lang), f(r["pl9"], 2, lang), f(r["plsib"], 2, lang), f(r["en"], 2, lang),
            f(100 * r["rt"], 1, lang), f(100 * r["lost"], 2, lang),
            ("+" if r["nfd"] >= 0 else ""), f(100 * r["nfd"], 1, lang)))
    return "\n".join(head + out)


def tabela_grega(lang):
    if lang == "pl":
        head = ["| tokenizer | wariant | tokeny PL FLORES (oryginał) | tokeny PL FLORES w NFD | kara NFD | decode(NFD) wraca jako NFD | jako NFC | zdanie przyjęte: NFC → NFD (tym wariantem) |",
                "|---|---|---:|---:|---:|---:|---:|---|"]
    else:
        head = ["| tokenizer | variant | PL FLORES tokens (original) | PL FLORES tokens in NFD | NFD penalty | decode(NFD) returns NFD | returns NFC | adopted sentence: NFC → NFD (this variant) |",
                "|---|---|---:|---:|---:|---:|---:|---|"]
    out = []
    for tid, t in GREGA["tokenizery"].items():
        for klucz, nazwa in (("bez", "plik autora (bez normalizatora)" if lang == "pl" else "author file (no normalizer)"),
                             ("z_NFC", "kopia + NFC (w pamięci)" if lang == "pl" else "copy + NFC (in memory)")):
            p = t["porownanie_NFD"][klucz]
            ex = t["przyklad_adoptowany"]["bez_normalizatora" if klucz == "bez" else "z_normalizatorem_NFC"]
            out.append("| %s | %s | %s | %s | %s%s%% | %d/1004 | %d/1004 | %d → %d |" % (
                tid, nazwa, liczba(p["tokeny_oryginal_PL_sib200"], lang), liczba(p["tokeny_NFD_PL_sib200"], lang),
                ("+" if p["kara_NFD_pct"] >= 0 else ""), f(p["kara_NFD_pct"], 1, lang),
                p["decode_zwraca_NFD"], p["decode_zwraca_NFC"],
                ex["tokeny_NFC"], ex["tokeny_NFD"]))
    return "\n".join(head + out)


def zrodla_tabela():
    out = ["| repo HF | rewizja (12 znaków; pełna w `zrodla_hf.json`) | SHA-256 `tokenizer.json` (12 znaków) | słownik wg leaderboard.json |",
           "|---|---|---|---:|"]
    for tid, e in ZRODLA_HF["tokenizery"].items():
        out.append("| `%s` | %s | %s | %s |" % (e["repo"], e["rewizja"][:12], e["sha256"][:12],
                                                  liczba(e["leaderboard_vocab_size"], "pl")))
    return "\n".join(out)


LB = ZRODLA_HF["leaderboard"]
DATA = META_HF["data"]
G = GREGA["tokenizery"]
M642 = GREGA["meta"]["zdanie_testowe_przyjete"]

PL = f"""# Hugging Face: tokenizery PiotrSty (zgłoszenie konkursowe) zmierzone tą samą procedurą + GregA a NFC (co by było)

Data pomiaru: {DATA}. Biblioteka `tokenizers` {META_HF["tokenizers"]}, Python {META_HF["python"]}, laptop, sam procesor.
Teksty i miary identyczne jak w `RAPORT.md` i `RAPORT_30.md`: te same bajty (SHA-256 w `teksty.json` sprawdzane przed pomiarem,
`skrypty/pomiar.py:measure` niezmieniony), `add_special_tokens=False`. Zmierzone: **8 plików z HF** (poniżej), doliczonych do
wcześniejszych 97 wpisów pomiarowych (67 + 30; w rankingach duplikat HF tego samego pliku `pOnczek-v3-128k-HF` liczony raz,
jak w `RAPORT.md`, więc rankingi obejmują 104 unikalne pliki: 46 + 24 + 34).

To jest pomiar **samej kompresji i cech technicznych**. Nie trenowaliśmy żadnego modelu.

## W skrócie

- **Nowe pliki naprawiają główną wadę starego katalogu `PiotrS/Hipek` (PR #39):** we wszystkich 8 tokenizerach HF jest token nowej
  linii `Ċ` (znak bajtu 0x0A w alfabecie ByteLevel), a round-trip dokładny na zestawie głównym to **100,0%** każdego z nich
  (stary Hipek: 80,1%, 1,51% bajtów zgubionych/zmienionych na zestawie głównym). Liczby są w tabelach niżej i w `wyniki_hf.json`.
- **Kompresja po polsku jest wyraźnie wyższa niż starego Hipka o podobnym rozmiarze.** Nowe 128k: PL dynaword {v("slayer-tokenizer-superbpe-128k","pl9")}–{v("HIP-tokenizer-128k","pl9")}
  wobec starego Hipek-128k {v("Hipek-128k","pl9")}; nowe 256k: {v("slayer-tokenizer-superbpe-256k","pl9")}–{v("HIP-tokenizer","pl9")} wobec starego Hipek-256k {v("Hipek-256k","pl9")}.
  Na PL FLORES (bez nowych linii, więc bez zawyżenia starego Hipka): nowe 128k {v("slayer-tokenizer-superbpe-128k","plsib")}–{v("HIP-tokenizer-128k","plsib")} wobec {v("Hipek-128k","plsib")};
  nowe 256k {v("slayer-tokenizer-superbpe-256k","plsib")}–{v("HIP-tokenizer","plsib")} wobec {v("Hipek-256k","plsib")}.
- **Miejsca w grupach (wg PL dynaword, wśród 97+8):** w 96k+ najlepszy jest `HIP-tokenizer` ({v("HIP-tokenizer","pl9")}, miejsce {miejsce("HIP-tokenizer")[0]}/{miejsce("HIP-tokenizer")[1]}),
  drugi `HIP-BEAT-256k` ({v("HIP-BEAT-256k","pl9")}); różnica 0,3% jest poniżej progu 1–2% przyjmowanego za rozstrzygający, więc tych dwóch nie rozróżnia.
  W 64k `slayer-tokenizer-superbpe-64k` ma {v("slayer-tokenizer-superbpe-64k","pl9")} (miejsce {miejsce("slayer-tokenizer-superbpe-64k")[0]}/{miejsce("slayer-tokenizer-superbpe-64k")[1]}; pierwszy jest Ania-tokv2-F3-clT {v("Ania-tokv2-F3-clT","pl9")}),
  a na PL FLORES superbpe-64k {v("slayer-tokenizer-superbpe-64k","plsib")} jest pierwszy w grupie 64k. W do 32k superbpe-32k ma {v("slayer-tokenizer-superbpe-32k","pl9")} (miejsce {miejsce("slayer-tokenizer-superbpe-32k")[0]}/{miejsce("slayer-tokenizer-superbpe-32k")[1]}).
- **Dwa wyjątki od „lossless" widać dopiero na BZP** (zestaw dodatkowy, 800 ogłoszeń): superbpe (4 pliki) odtwarzają 793/800 dokumentów —
  w 7 dokumentach znak spoza BMP U+100000/U+100001 wraca jako U+FFFD; `HIP-tokenizer` i `HIP-tokenizer-128k` w ogóle nie kodują tych
  7 dokumentów (błąd biblioteki o brakującym `unk_id`), więc dla nich pełny pomiar z BZP nie istnieje i niżej kolumna BZP ma kreskę
  (zmierzono je procedurą z `--bez-bzp`, błąd jest zapisany w `wyniki_hf.json`). HIP-BEAT i HIP-BEAT-256k mają BZP 800/800.
- **Pełne 256 tokenów bajtowych ByteLevel jako pojedyncze znaki mają tylko oba HIP-BEAT (256/256).** Pozostałe sześć ma 238/256
  (superbpe 32k/64k) albo 240/256 (superbpe 128k/256k, HIP-tokenizer, HIP-tokenizer-128k); brakuje im tych samych bajtów
  192, 193 i 242–255 (superbpe 32k/64k dodatkowo 238 i 241). Token `Ċ` (bajt 10) jest obecny we wszystkich ośmiu.
- **Kara NFD jest odwrotna niż w starym Hipku:** nowe pliki nie mają normalizacji, więc polski tekst w NFD kosztuje o +65,7% do +99,6%
  więcej tokenów (stary Hipek z NFKC: 0,0%). Są natomiast dokładne względem NFD: decode po NFD wraca jako NFD w 1004/1004 zdaniach PL.
- **GregA NFC (co by było, sekcja niżej):** dodanie normalizatora NFC do kopii plików GregA v6.0c ściąga karę NFD z +56,4% / +57,2%
  do 0,0% bez zmiany rozmiaru słownika; na tekstach już w NFC liczby tokenów się nie zmieniają. Dokładnego przykładu autora „23 zamiast 39"
  nie da się odtworzyć z jego komentarza, bo komentarz nie podaje treści zdania — przyjęto jawnie inne zdanie (z kodu autora), podane niżej.

## Źródła: Space konkursu i rewizje

Space konkursu: `SlayerLab/slayer-of-tokenizers-leaderboard`. Plik `leaderboard.json`:
- URL (przypięta rewizja Space): {LB["url"]}
- URL (main): {LB["url_main"]}
- rewizja Space (commit): `{LB["space_rewizja"]}`
- SHA-256 pliku `leaderboard.json`: `{LB["sha256_pliku"]}` ({liczba(LB["bajty"], "pl")} bajtów)

Dla każdego z 8 repo rewizja pochodzi z `leaderboard.json` (pole `revision`); we wszystkich ośmiu jest równa aktualnemu
commitowi HF w dniu pobrania (2026-12-13) — zaznaczone w `zrodla_hf.json` polem `zgodna_z_aktualnym`. Pobrano wyłącznie
`tokenizer.json` i `tokenizer_config.json` (pliku `special_tokens_map.json` nie ma w żadnym z ośmiu repo); wag nie pobierano,
tokenów HF nie używano. Pełne rewizje, adresy URL i SHA-256 każdego pliku: `zrodla_hf.json` (skrypt `skrypty/pobierz_hf.py`).

{zrodla_tabela()}

## Wyniki: 8 tokenizerów HF

Bajty na token (więcej = mniej tokenów). Miejsce wg „PL dynaword (9)" w grupie słownika, wśród 97+8 (bez duplikatu HF, patrz wyżej).
Kreska w kolumnie BZP = pełny pomiar padł na kodowaniu BZP (komunikat w `wyniki_hf.json`, pole `bzp_blad_kodowania`).

{tabela("pl")}

{tabela_tech("pl")}

Uwagi do tabeli technicznej:
- Podobnie jak w `RAPORT.md`: „bajty zgubione/zmienione" i round-trip liczą zestaw główny. Na BZP (poza zestawem głównym):
  superbpe 793/800, HIP-BEAT 800/800; HIP-tokenizer/-128k nie kodują 7 dokumentów BZP ze znakiem U+100000.
- Znaki U+100000/U+100001 występują w BZP w 7 dokumentach (indeksy 130, 435, 598, 625, 686, 740, 778). Dla superbpe kodowanie
  ich nie przerywa, ale decode zwraca U+FFFD w miejscu tych znaków (pierwsza różnica w `wyniki_hf.json`). Dla HIP-tokenizer/-128k
  ten sam znak kończy się błędem `Encountered an unknown token but unk_id is missing`, bo bajt 0xF4 nie jest tokenem w słowniku
  i model Unigram nie ma `unk_id`. HIP-BEAT ma bajt 0xF4 jako token, więc koduje te dokumenty poprawnie.
- Tokeny specjalne: wszystkie 8 plików ma 0 tokenów dodanych/specjalnych w `tokenizer.json`.
- Kod jest najsłabszą kolumną tych tokenizerów względem liderów grup (przykład: Python superbpe-64k {v("slayer-tokenizer-superbpe-64k","py")}
  wobec {v("Slayer-v11.1-64k-PP","py")} dla Slayer-v11.1-64k-PP; superbpe-256k {v("slayer-tokenizer-superbpe-256k","py")} wobec {v("pOnczek-v4-128k","py")} dla pOnczek-v4-128k).

### Cyfry

{tabela_cyfr("pl")}

Podział liczb nie jest regułą grupowania jak u Slayera/GregA: w próbach widać grupy statystyczne BPE/Unigram
(szczegóły prób są w `wyniki_hf.json`). Lata 1900–2099 to zwykle 1–2 tokeny (kolumna wyżej).

## Porównanie ze starym PiotrS/Hipek

Stary katalog z PR #39 (`PiotrS/Hipek/`, wersja NFKC z zajęć) vs nowe pliki HF zgłoszone do konkursu. „HIP-tokenizer" w leaderboardzie
ma słownik 262 089 (klasa 256K), choć nazwa rozmiaru nie niesie.

{tabela_stary_nowy("pl")}

- Stary Hipek: round-trip 80,1% na zestawie głównym, bo w słowniku nie ma tokenu nowej linii; liczby kompresji
  poza FLORES są przez to lekko zawyżone (opisane w `RAPORT.md`, nie korygowano ich).
- Nowe pliki: `Ċ` jest obecny we wszystkich, round-trip na zestawie głównym 100,0%, bajtów zgubionych 0,00% — z wyjątkiem BZP
  opisanym wyżej (superbpe 793/800, HIP-tokenizer/-128k błąd kodowania 7 dokumentów). Normalizacji nie ma żaden z nowych,
  więc kara NFD jest wysoka (+65,7%…+99,6%) zamiast 0,0% starego NFKC.
- Twierdzeń o sondzie modelowej (BPB) z PR #39 ten pomiar nie sprawdza — tak jak w `RAPORT.md` mierzona jest kompresja,
  nie jakość modelu.

## GregA v6.0c a normalizacja NFC (analiza „co by było")

To nie jest wynik opublikowanego pliku GregA. Plik autora (`GregA-v6.0c-64k`, `-128k`, bez normalizatora) zmierzono jak w `RAPORT.md`;
osobno zmierzono kopie tych samych plików w pamięci z dodanym normalizatorem `NFC` (`skrypty/grega_nfc.py`, zapis kopii tylko do
katalogu tymczasowego; SHA-256 pliku autora przed i po pomiarze zgodne, zapisane w `wyniki_grega_nfc.json`).

{tabela_grega("pl")}

- Przykład autora: komentarz GregA w PR #42 z 2026-12-13 (https://github.com/slayerlabs/tokenizer/pull/42#issuecomment-7670252168)
  mówi, że zdanie testowe w NFD daje z normalizatorem NFC te same 23 tokeny co w NFC, zamiast 39. **Treści zdania komentarz nie podaje**,
  więc dokładnego przykładu 23 vs 39 nie da się odtworzyć z komentarza.
- Przyjęte zdanie testowe (jawnie): „{M642}" — przypadek brzegowy `nfc_polish` z kodu autora
  w tym samym PR (`GregA/code/checks_v6.py`, gałąź `grega-v6` @41b38f60146ab208aa7e0b2f8f8d63e0c021b258).
  Na nim: 64k liczy 20 tokenów w NFC, 40 w NFD bez normalizatora i 20 w NFD z kopią NFC; 128k odpowiednio 18, 36 i 18.
  Mechanizm z komentarza (NFC ściąga karę NFD do zera) zachodzi, ale liczby 23/39 nie są odtworzeniem przykładu autora.
- Skala korpusu (PL FLORES w NFD): bez normalizatora +56,4% (64k) i +57,2% (128k) — tak jak w `RAPORT.md`; kopia z NFC: +0,0% w obu.
  Rozmiar słownika się nie zmienia (64k: {liczba(G["GregA-v6.0c-64k"]["z_normalizatorem_NFC_kopia"]["slownik"]["rozmiar"], "pl")}, 128k: {liczba(G["GregA-v6.0c-128k"]["z_normalizatorem_NFC_kopia"]["slownik"]["rozmiar"], "pl")} w obu wariantach).
- Cena zmiany semantyki: z kopią NFC decode(NFD) wraca jako NFC (1004/1004), a jako NFD tylko w 17 zdaniach bez znaków diakrytycznych;
  bez normalizatora jest odwrotnie (jako NFD 1004/1004). Na tekstach już w NFC (cały zestaw główny: 0 dokumentów spoza NFC)
  liczby tokenów obu wariantów są identyczne. Jedyna różnica w tokenach jest na BZP: 5 dokumentów spoza NFC,
  kopia NFC ma tam o {liczba(abs(G["GregA-v6.0c-64k"]["tokeny_wg_korpusow_bez_vs_z_NFC"]["BZP_800"]["roznica"]), "pl")} (64k) i
  {liczba(abs(G["GregA-v6.0c-128k"]["tokeny_wg_korpusow_bez_vs_z_NFC"]["BZP_800"]["roznica"]), "pl")} (128k) tokenów mniej,
  a round-trip dokładny BZP spada z 800/800 do 795/800, bo te 5 dokumentów wraca w NFC zamiast w oryginalnym NFD
  (round-trip wobec NFC(x) pozostaje 800/800). To jest właśnie profil tokenizerów z normalizacją NFC (np. Slayer-v9.2-64k w `RAPORT.md`).
- Uzasadnienie autora, dlaczego plik nie ma normalizatora (upstream llama.cpp nie wykonuje go dla BPE; w jego łatce do llama.cpp
  NFC to jedna linia) — przytaczane za komentarzem i `DESIGN.md` PR #42. Tu mierzona jest tylko biblioteka `tokenizers`;
  zgodności z llama.cpp nie sprawdzaliśmy.

## Ograniczenia

- Tylko kompresja i cechy techniczne; nie trenowaliśmy żadnego modelu, więc o sondach/BPB nic tu nie wynika.
- Małe próbki (ok. 130 KB na domenę dynaword): różnice poniżej 1–2% nie są rozstrzygające (np. HIP-tokenizer wobec HIP-BEAT-256k: 0,3%).
- Kod to Python i C z jednego projektu (CPython). Brak m.in. sesji agentowych/JSON, pod które część tych tokenizerów była robiona.
- Nie wiemy, które teksty testowe były w danych treningowych poszczególnych tokenizerów (dynaword jest publiczny); PL FLORES jest od tego wolniejszy.
- HIP-tokenizer i HIP-tokenizer-128k: kolumna BZP pusta z powodu błędu kodowania 7 dokumentów (opis wyżej); pozostałe korpusy zmierzono pełni.
- Zgodności z llama.cpp nie sprawdzaliśmy (dotyczy też uwagi GregA o normalizatorze).

## Jak odtworzyć

```
python -I skrypty/pobierz_hf.py       # zrodla_hf.json + tokenizery/ (rewizje z leaderboard.json)
python -I skrypty/pomiar_hf.py        # wyniki_hf.json (niezmieniony pomiar.measure)
python -I skrypty/grega_nfc.py        # wyniki_grega_nfc.json (kopia GregA + NFC, plik autora nietknięty)
python -I skrypty/raport_hf.py        # RAPORT_HF_HIPEK.md, RAPORT_HF_HIPEK_EN.md
python tests/test_hf_grega.py         # testy tego kroku
python tests/test_czytnik_wlasny.py   # testy z TOK-30
```

Pliki: `wyniki_hf.json`, `wyniki_grega_nfc.json`, `zrodla_hf.json`.

STATUS=GOTOWE
"""

EN = f"""# Hugging Face: PiotrSty tokenizers (contest submission) measured with the same procedure + GregA and NFC (what-if)

Measured {DATA} with `tokenizers` {META_HF["tokenizers"]}, Python {META_HF["python"]}, on a laptop CPU.
Texts and measures are identical to `RAPORT.md` and `RAPORT_30.md`: byte-identical input (SHA-256 in `teksty.json`, checked before
measuring; unchanged `skrypty/pomiar.py:measure`), `add_special_tokens=False`. Measured: **8 files from HF** (below), added to the
previous 97 measurement entries (67 + 30; in rankings the duplicate HF copy `pOnczek-v3-128k-HF` of the same file is counted once,
as in `RAPORT.md`, so rankings cover 104 unique files: 46 + 24 + 34).

This measures **compression and technical properties only**. No model was trained.

## In short

- **The new files fix the main flaw of the old `PiotrS/Hipek` catalogue (PR #39):** all 8 HF tokenizers contain the newline token `Ċ`
  (the ByteLevel character for byte 0x0A), and exact round-trip on the main set is **100.0%** for each (old Hipek: 80.1%, 1.51% of bytes
  lost/changed on the main set).
- **Polish compression is clearly higher than the old Hipek of similar size.** New 128k: PL dynaword {v("slayer-tokenizer-superbpe-128k","pl9",2,"en")}–{v("HIP-tokenizer-128k","pl9",2,"en")}
  vs old Hipek-128k {v("Hipek-128k","pl9",2,"en")}; new 256k: {v("slayer-tokenizer-superbpe-256k","pl9",2,"en")}–{v("HIP-tokenizer","pl9",2,"en")} vs old Hipek-256k {v("Hipek-256k","pl9",2,"en")}.
  On PL FLORES (no newlines, so no inflation for old Hipek): new 128k {v("slayer-tokenizer-superbpe-128k","plsib",2,"en")}–{v("HIP-tokenizer-128k","plsib",2,"en")} vs {v("Hipek-128k","plsib",2,"en")};
  new 256k {v("slayer-tokenizer-superbpe-256k","plsib",2,"en")}–{v("HIP-tokenizer","plsib",2,"en")} vs {v("Hipek-256k","plsib",2,"en")}.
- **Places in size groups (by PL dynaword, among 97+8):** in 96k+ first is `HIP-tokenizer` ({v("HIP-tokenizer","pl9",2,"en")}, place {miejsce("HIP-tokenizer")[0]}/{miejsce("HIP-tokenizer")[1]}),
  second `HIP-BEAT-256k` ({v("HIP-BEAT-256k","pl9",2,"en")}); the 0.3% gap is below the 1–2% meaningfulness threshold used here.
  In 64k `slayer-tokenizer-superbpe-64k` has {v("slayer-tokenizer-superbpe-64k","pl9",2,"en")} (place {miejsce("slayer-tokenizer-superbpe-64k")[0]}/{miejsce("slayer-tokenizer-superbpe-64k")[1]}; first there is Ania-tokv2-F3-clT {v("Ania-tokv2-F3-clT","pl9",2,"en")}),
  and on PL FLORES superbpe-64k {v("slayer-tokenizer-superbpe-64k","plsib",2,"en")} is first in the 64k group. Up to 32k superbpe-32k has {v("slayer-tokenizer-superbpe-32k","pl9",2,"en")} (place {miejsce("slayer-tokenizer-superbpe-32k")[0]}/{miejsce("slayer-tokenizer-superbpe-32k")[1]}).
- **Two exceptions to "lossless" appear only on BZP** (additional set, 800 notices): superbpe (4 files) reproduce 793/800 documents —
  in 7 documents an astral-plane private-use character U+100000/U+100001 comes back as U+FFFD; `HIP-tokenizer` and `HIP-tokenizer-128k`
  do not encode those 7 documents at all (library error for a missing `unk_id`), so their full measurement with BZP does not exist and the
  BZP column below is a dash (they were measured with `--bez-bzp`; the error is recorded in `wyniki_hf.json`). HIP-BEAT and HIP-BEAT-256k have BZP 800/800.
- **All 256 single-character ByteLevel byte tokens occur only in both HIP-BEAT files (256/256).** The other six have 238/256
  (superbpe 32k/64k) or 240/256 (superbpe 128k/256k, HIP-tokenizer, HIP-tokenizer-128k); bytes 192, 193 and 242–255 are missing
  (superbpe 32k/64k additionally 238 and 241). Token `Ċ` (byte 10) is present in all eight.
- **The NFD penalty is the reverse of old Hipek:** the new files have no normalizer, so Polish text in NFD costs +65.7% to +99.6% more
  tokens (old Hipek with NFKC: 0.0%). They are exact w.r.t. NFD though: decode after NFD returns NFD for 1004/1004 PL sentences.
- **GregA NFC (what-if, section below):** adding an NFC normalizer to a copy of GregA v6.0c files brings the NFD penalty from +56.4% / +57.2%
  to 0.0% without changing vocabulary size; token counts on already-NFC texts do not change. The author's exact "23 instead of 39" example
  cannot be reproduced from his comment because the comment does not give the test sentence — an explicitly adopted sentence is used below.

## Sources: contest Space and revisions

Contest Space: `SlayerLab/slayer-of-tokenizers-leaderboard`. File `leaderboard.json`:
- URL (pinned Space revision): {LB["url"]}
- URL (main): {LB["url_main"]}
- Space revision (commit): `{LB["space_rewizja"]}`
- SHA-256 of `leaderboard.json`: `{LB["sha256_pliku"]}` ({liczba(LB["bajty"], "en")} bytes)

For each of the 8 repos the revision comes from `leaderboard.json` (field `revision`); in all eight it equals the current HF commit
on the download date (2026-12-13) — marked in `zrodla_hf.json` (`zgodna_z_aktualnym`). Only `tokenizer.json` and `tokenizer_config.json`
were downloaded (no `special_tokens_map.json` exists in any of the eight repos); no weights, no HF tokens.
Full revisions, URLs and SHA-256 of every file: `zrodla_hf.json` (script `skrypty/pobierz_hf.py`).

## Results: 8 HF tokenizers

Bytes per token (higher = fewer tokens). Place by "PL dynaword (9)" in the vocabulary group, among 97+8 (duplicate HF excluded, see above).
A dash in BZP = the full measurement failed when encoding BZP (message in `wyniki_hf.json`, field `bzp_blad_kodowania`).

{tabela("en")}

{tabela_tech("en")}

Notes: on BZP (outside the main set) superbpe reproduces 793/800 and HIP-BEAT 800/800; HIP-tokenizer/-128k fail to encode the 7 BZP
documents containing U+100000. All 8 files have 0 added/special tokens in `tokenizer.json`. Code is the weakest column of these tokenizers
relative to group leaders (e.g. Python: superbpe-64k {v("slayer-tokenizer-superbpe-64k","py",2,"en")} vs Slayer-v11.1-64k-PP {v("Slayer-v11.1-64k-PP","py",2,"en")}).

### Digits

{tabela_cyfr("en")}

Digit splitting is statistical (BPE/Unigram), not a fixed grouping rule as in Slayer/GregA; years 1900–2099 are usually 1–2 tokens.

## Comparison with old PiotrS/Hipek

Old catalogue from PR #39 (`PiotrS/Hipek/`, NFKC version) vs the new HF files submitted to the contest.
`HIP-tokenizer` has vocabulary 262,089 in the leaderboard (256K class) although its name carries no size.

{tabela_stary_nowy("en")}

Old Hipek: exact round-trip 80.1% on the main set because its vocabulary has no newline token; its compression
figures outside FLORES are therefore slightly inflated (not corrected here, as in `RAPORT.md`). The new files have `Ċ`, 100.0% exact
round-trip and 0.00% bytes lost on the main set — except BZP details above. None of the new files has a normalizer, so the NFD penalty is
high (+65.7%…+99.6%) instead of old NFKC 0.0%. Model-probe (BPB) claims from PR #39 are not tested here, as in `RAPORT.md`.

## GregA v6.0c and NFC normalization (what-if analysis)

This is not a result for GregA's published file. The author files (`GregA-v6.0c-64k`, `-128k`, no normalizer) were measured as in
`RAPORT.md`; separately, in-memory copies with an added `NFC` normalizer were measured (`skrypty/grega_nfc.py`, copy written only to a
temporary directory; author-file SHA-256 before/after recorded in `wyniki_grega_nfc.json`).

{tabela_grega("en")}

- Author's example: GregA's comment in PR #42 (2026-12-13,
  https://github.com/slayerlabs/tokenizer/pull/42#issuecomment-7670252168) says a test sentence in NFD gives, with an NFC normalizer,
  the same 23 tokens as in NFC, instead of 39. **The comment does not give the sentence**, so the exact 23 vs 39 example cannot be
  reproduced from the comment.
- Adopted test sentence (explicit): "{M642}" — the `nfc_polish` edge case from the author's code in the same PR
  (`GregA/code/checks_v6.py`, branch `grega-v6` @41b38f60146ab208aa7e0b2f8f8d63e0c021b258). On it: 64k counts 20 tokens in NFC,
  40 in NFD without a normalizer and 20 in NFD with the NFC copy; 128k respectively 18, 36 and 18. The mechanism from the comment
  (NFC removes the NFD penalty) holds, but 23/39 is not a reproduction of the author's example.
- Corpus scale (PL FLORES in NFD): without a normalizer +56.4% (64k) and +57.2% (128k), as in `RAPORT.md`; with the NFC copy +0.0% in both.
  Vocabulary size does not change. Token counts on already-NFC texts (the whole main set: 0 non-NFC documents) are identical in both
  variants. The only token difference is on BZP (5 non-NFC documents): the NFC copy has
  {liczba(abs(G["GregA-v6.0c-64k"]["tokeny_wg_korpusow_bez_vs_z_NFC"]["BZP_800"]["roznica"]), "en")} (64k) and
  {liczba(abs(G["GregA-v6.0c-128k"]["tokeny_wg_korpusow_bez_vs_z_NFC"]["BZP_800"]["roznica"]), "en")} (128k) fewer tokens there, and exact BZP
  round-trip drops from 800/800 to 795/800 because those 5 documents come back in NFC instead of original NFD
  (round-trip vs NFC(x) stays 800/800) — with the NFC copy, decode(NFD) returns NFC for 1004/1004 PL sentences (NFD only for 17
  diacritic-free ones), inversely to the unnormalized file. llama.cpp behaviour (author's stated reason for shipping no normalizer)
  was not tested here; only the `tokenizers` library was measured.

## Limitations

Compression and technical properties only; no model was trained, so nothing here speaks to model probes/BPB. Small samples: differences
below 1–2% are not meaningful (e.g. HIP-tokenizer vs HIP-BEAT-256k: 0.3%). Code is Python and C from one project; no agent sessions/JSON.
Training-data overlap with the public dynaword sample is unknown (PL FLORES is cleaner). HIP-tokenizer/-128k have an empty BZP column due
to the encoding error on 7 documents (above). llama.cpp parity was not checked.

## Reproduce

```
python -I skrypty/pobierz_hf.py
python -I skrypty/pomiar_hf.py
python -I skrypty/grega_nfc.py
python -I skrypty/raport_hf.py
python tests/test_hf_grega.py
python tests/test_czytnik_wlasny.py
```

Files: `wyniki_hf.json`, `wyniki_grega_nfc.json`, `zrodla_hf.json`.

STATUS=GOTOWE
"""


def _szkic39():
    rows = []
    for tid in HF_IDS:
        r = ROWS[tid]
        tb = r["tb256"]
        bzp = "–" if r["bzp"] is None else f(r["bzp"], 2, "pl")
        rows.append("| %s | %s | %s | %s | %s | %s%% | +%s%% | %d/256 |" % (
            tid, liczba(r["V"], "pl"), v(tid, "pl9"), v(tid, "plsib"), bzp,
            f(100 * r["rt"], 1, "pl"), f(100 * r["nfd"], 1, "pl"), tb["obecne_jako_pojedyncze"]))
    tab = "\n".join(["| tokenizer | słownik | PL dynaword | PL FLORES | BZP | round-trip (zestaw główny) | kara NFD | tokeny bajtowe ByteLevel |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|"] + rows)
    return f"""## PR #39 — tokenizery HF (PiotrSty)

Zmierzyliśmy pliki z Hugging Face wskazane w zgłoszeniu konkursowym (rewizje z `leaderboard.json` Space
`SlayerLab/slayer-of-tokenizers-leaderboard`, SHA-256 `leaderboard.json` `{LB["sha256_pliku"]}`),
tą samą procedurą i tymi samymi tekstami co pozostałe tokenizery. Wyniki (bajty na token):

{tab}

- Miejsca wg PL dynaword w grupach słownika (wśród 97 wcześniejszych + tych 8, bez duplikatu HF tego samego pliku):
  `HIP-tokenizer` {miejsce("HIP-tokenizer")[0]}/{miejsce("HIP-tokenizer")[1]} w 96k+, `HIP-BEAT-256k` {miejsce("HIP-BEAT-256k")[0]}/{miejsce("HIP-BEAT-256k")[1]} w 96k+,
  `slayer-tokenizer-superbpe-64k` {miejsce("slayer-tokenizer-superbpe-64k")[0]}/{miejsce("slayer-tokenizer-superbpe-64k")[1]} w 64k, `slayer-tokenizer-superbpe-32k` {miejsce("slayer-tokenizer-superbpe-32k")[0]}/{miejsce("slayer-tokenizer-superbpe-32k")[1]} w do 32k.
- Token nowej linii `Ċ` jest obecny we wszystkich 8; round-trip dokładny na zestawie głównym wynosi 100,0% dla każdego.
  Dla porównania: pliki z katalogu `PiotrS/Hipek` (128k/200k/256k) miały 80,1% i 0/800 na BZP.
- Tokeny bajtowe ByteLevel jako pojedyncze znaki: HIP-BEAT i HIP-BEAT-256k mają 256/256; superbpe-128k/256k oraz
  HIP-tokenizer/-128k mają 240/256; superbpe-32k/64k mają 238/256. Brakuje bajtów 192, 193, 242–255
  (superbpe 32k/64k dodatkowo 238 i 241).
- Na BZP: HIP-BEAT i HIP-BEAT-256k odtwarzają 800/800 dokumentów. Cztery superbpe odtwarzają 793/800 — w 7 dokumentach
  znak U+100000/U+100001 wraca jako U+FFFD. `HIP-tokenizer` i `HIP-tokenizer-128k` nie kodują tych 7 dokumentów
  (błąd `tokenizers`: brak `unk_id`); dla nich kolumna BZP powyżej ma kreskę, pozostałe korpusy są zmierzone.
- Kara NFD: od +65,7% do +99,6% (brak normalizatora). Decode po polskich zdaniach w NFD wraca jako NFD w 1004/1004 przypadkach
  dla każdego z 8.
- Python: superbpe-32k {v("slayer-tokenizer-superbpe-32k","py")}, superbpe-64k {v("slayer-tokenizer-superbpe-64k","py")}, superbpe-128k {v("slayer-tokenizer-superbpe-128k","py")},
  superbpe-256k {v("slayer-tokenizer-superbpe-256k","py")}; HIP-BEAT {v("HIP-BEAT","py")}, HIP-BEAT-256k {v("HIP-BEAT-256k","py")}.
"""


def _szkic42():
    g64 = G["GregA-v6.0c-64k"]
    g128 = G["GregA-v6.0c-128k"]
    return f"""## PR #42 — GregA v6.0c a normalizacja NFC

Sprawdziliśmy kopie plików v6.0c z dodanym normalizatorem NFC (tylko kopia w pamięci; plik autora bez zmian,
SHA-256 zgodny przed i po). Plik opublikowany: kara NFD na PL FLORES +56,4% (64k) i +57,2% (128k);
decode po NFD wraca jako NFD w 1004/1004 zdaniach. Kopia z NFC: kara NFD +0,0% w obu rozmiarach,
rozmiar słownika bez zmian (64k {liczba(65536,"pl")}, 128k {liczba(131072,"pl")}),
decode po NFD wraca jako NFC w 1004/1004 zdaniach. Liczby tokenów na tekstach już w NFC są identyczne
w obu wariantach; różnica występuje tylko na BZP (5 dokumentów spoza NFC): kopia NFC ma tam o 207 (64k)
i o 178 (128k) tokenów mniej, a round-trip dokładny BZP wynosi 795/800 zamiast 800/800
(round-trip wobec NFC(x): 800/800).

Komentarz z 2026-12-13 podaje liczby 23 i 39, ale nie podaje zdania testowego, więc dokładny przykład
nie jest odtwarzalny z komentarza. Przyjęte przez nas zdanie: „{M642}".
Na nim kopia 64k liczy: NFC {g64["przyklad_adoptowany"]["bez_normalizatora"]["tokeny_NFC"]} tokenów,
NFD bez normalizatora {g64["przyklad_adoptowany"]["bez_normalizatora"]["tokeny_NFD"]},
NFD z kopią NFC {g64["przyklad_adoptowany"]["z_normalizatorem_NFC"]["tokeny_NFD"]};
kopia 128k odpowiednio {g128["przyklad_adoptowany"]["bez_normalizatora"]["tokeny_NFC"]}, {g128["przyklad_adoptowany"]["bez_normalizatora"]["tokeny_NFD"]}
i {g128["przyklad_adoptowany"]["z_normalizatorem_NFC"]["tokeny_NFD"]}.
"""


SZKICE = f"""# Szkice odpowiedzi do PR #39 i #42 (13.12.2026, NIEOPUBLIKOWANE)

Tylko zmierzone fakty (tą samą procedurą i tymi samymi tekstami co w `RAPORT.md`; liczby w `wyniki_hf.json` i `wyniki_grega_nfc.json`).
Żaden szkic nie został wysłany.

---

{_szkic39()}
---

{_szkic42()}
"""

for name, text in (("RAPORT_HF_HIPEK.md", PL), ("RAPORT_HF_HIPEK_EN.md", EN),
                   ("SZKICE_ODPOWIEDZI_13_12.md", SZKICE)):
    with open(os.path.join(ROOT, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(name, len(text))
