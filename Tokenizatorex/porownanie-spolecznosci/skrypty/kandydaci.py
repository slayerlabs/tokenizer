"""Lista tokenizerów do pomiaru: skąd pobrać plik (GitHub: repo slayerlabs/tokenizer, stały commit; HF: publiczne repo).

Każdy wpis: id, autor, pr (numer PR albo None), grupa źródła, źródło (gh|hf|lokalny), ref/repo, ścieżka.
"""
MAIN = "418e07d22ee08efa62360c3a42071da842d7aeb4"      # slayerlabs/tokenizer main, 12.12.2026
PR37 = "6159d881f4e61ab08c79e61b4a6789bc17e88ef9"
PR38 = "1bc542b7ad031abfa89ac1dfb53fcdfac29aa236"
PR39 = "50d7b4c7cb32a47c3f155e5faf914727d4e6dfc8"
PR43 = "267dbd90ccdad45d0f139f987fa8deae5d9bc8db"


def gh(id_, autor, pr, ref, path, rola="kandydat PR"):
    return {"id": id_, "autor": autor, "pr": pr, "zrodlo": "gh", "ref": ref, "sciezka": path, "rola": rola}


def hf(id_, autor, repo, rola="oficjalny", pr=None):
    return {"id": id_, "autor": autor, "pr": pr, "zrodlo": "hf", "repo": repo, "sciezka": "tokenizer.json", "rola": rola}


K = [
    # --- kandydaci z PR #36-#44
    gh("pOnczek-v1-64k", "Aleksander O (pOnczek)", 36, MAIN, "Aleksander O/pOnczek/tokenizer-v1-64k.json"),
    gh("pOnczek-v1-96k", "Aleksander O (pOnczek)", 36, MAIN, "Aleksander O/pOnczek/tokenizer-96k.json"),
    gh("pOnczek-v1-128k", "Aleksander O (pOnczek)", 36, MAIN, "Aleksander O/pOnczek/tokenizer-128k.json"),
    gh("pOnczek-v2-64k", "Aleksander O (pOnczek)", 40, MAIN, "Aleksander O/pOnczek/tokenizer-v2-64k.json"),
    gh("pOnczek-v3-32k", "Aleksander O (pOnczek)", 41, MAIN, "Aleksander O/pOnczek/tokenizer-v3-32k.json"),
    gh("pOnczek-v3-64k", "Aleksander O (pOnczek)", 41, MAIN, "Aleksander O/pOnczek/tokenizer-v3-64k.json"),
    gh("pOnczek-v3-128k", "Aleksander O (pOnczek)", 41, MAIN, "Aleksander O/pOnczek/tokenizer-v3-128k.json"),
    hf("pOnczek-v3-128k-HF", "Aleksander O (pOnczek)", "SlayerLab/pOnczek-v3-128k", rola="kandydat PR (kopia HF)", pr=41),
    gh("Slayer-v9-64k-Arek", "Arek (Slayer)", 37, PR37, "Arek/Slayer/slayer-v9-64k/tokenizer.json"),
    gh("Kuba-tok64k", "Kuba", 38, PR38, "Kuba/tok64k/tokenizer.json"),
    gh("Hipek-128k", "PiotrS (Hipek)", 39, PR39, "PiotrS/Hipek/tokenizer-128k.json"),
    gh("Hipek-200k", "PiotrS (Hipek)", 39, PR39, "PiotrS/Hipek/tokenizer-200k.json"),
    gh("Hipek-256k", "PiotrS (Hipek)", 39, PR39, "PiotrS/Hipek/tokenizer-256k.json"),
    gh("GregA-v6.0c-64k", "GregA", 42, MAIN, "GregA/published/v6.0c/grega-multi-v6.0c-64k.json"),
    gh("GregA-v6.0c-128k", "GregA", 42, MAIN, "GregA/published/v6.0c/grega-multi-v6.0c-128k.json"),
    gh("Aciciapla-v0.2-64k", "dariosl (Aciciapla)", 43, PR43, "dariosl/published/aciciapla-pl-en-code-64k/tokenizer.json"),
    gh("Aciciapla-v0.2-64k-ns", "dariosl (Aciciapla)", 43, PR43, "dariosl/published/aciciapla-pl-en-code-64k-ns/tokenizer.json"),
    gh("Aciciapla-v0.2-128k", "dariosl (Aciciapla)", 43, PR43, "dariosl/published/aciciapla-pl-en-code-128k/tokenizer.json"),
    gh("Aciciapla-v0.2-128k-ns", "dariosl (Aciciapla)", 43, PR43, "dariosl/published/aciciapla-pl-en-code-128k-ns/tokenizer.json"),
    gh("Ania-tokv2-F0-cl", "Ania (tokv2)", 44, MAIN, "Ania/tokv2/final/F0-cl.json"),
    gh("Ania-tokv2-F1-cl", "Ania (tokv2)", 44, MAIN, "Ania/tokv2/final/F1-cl.json"),
    gh("Ania-tokv2-F2-kur40dr", "Ania (tokv2)", 44, MAIN, "Ania/tokv2/final/F2-kur40dr.json"),
    gh("Ania-tokv2-F3-clT", "Ania (tokv2)", 44, MAIN, "Ania/tokv2/final/F3-clT.json"),
    # --- oficjalne (HF SlayerLab)
    hf("Slayer-v9.1-64k", "SlayerLab", "SlayerLab/slayer-tokenizer-v9.1-64k"),
    hf("Slayer-v9.1-128k", "SlayerLab", "SlayerLab/slayer-tokenizer-v9.1-128k"),
    hf("Slayer-v9.2-64k", "SlayerLab", "SlayerLab/slayer-tokenizer-v9.2-64k"),
    hf("Slayer-v10-32k-PP", "SlayerLab", "SlayerLab/slayer-tokenizer-v10-32k-pathpiece"),
    hf("Slayer-v10-128k-PP", "SlayerLab", "SlayerLab/slayer-tokenizer-v10-128k-pathpiece"),
    hf("Slayer-v10-256k-PP", "SlayerLab", "SlayerLab/slayer-tokenizer-v10-256k-pathpiece"),
    hf("Slayer-v11.1-64k-BPE", "SlayerLab", "SlayerLab/slayer-tokenizer-v11.1-64k-bpe"),
    hf("Slayer-v11.1-64k-PP", "SlayerLab", "SlayerLab/slayer-tokenizer-v11.1-64k-pathpiece"),
    hf("Slayer-v11.1-96k-BPE", "SlayerLab", "SlayerLab/slayer-tokenizer-v11.1-96k-bpe"),
    hf("Slayer-v11.1-96k-PP", "SlayerLab", "SlayerLab/slayer-tokenizer-v11.1-96k-pathpiece"),
    hf("Slayer-v11.1-128k-BPE", "SlayerLab", "SlayerLab/slayer-tokenizer-v11.1-128k-bpe"),
    hf("Slayer-v11.1-128k-PP", "SlayerLab", "SlayerLab/slayer-tokenizer-v11.1-128k-pathpiece"),
    hf("pOnczek-v4-128k", "Aleksander O (pOnczek)", "SlayerLab/pOnczek-v4-128k"),
    hf("TOKENIZATOREX-2.2-16k", "nasz", "SlayerLab/tokenizatorex-2.2-16k", rola="nasz"),
    hf("TOKENIZATOREX-2.2-24k", "nasz", "SlayerLab/tokenizatorex-2.2-24k", rola="nasz"),
    hf("TOKENIZATOREX-2.2-32k", "nasz", "SlayerLab/tokenizatorex-2.2-32k", rola="nasz"),
]

# --- inne foldery autorów w main (wszystkie pliki .json wyglądające na tokenizer; ładowanie zdecyduje)
_INNE = {
    "Ania (tok64k)": ["Ania/tok64k/tokenizer.json", "Ania/tok64k/tokenizer-128k.json",
                      "Ania/tok64k/tokenizer-160k.json", "Ania/tok64k/tokenizer-200k.json"],
    "Arek": ["Arek/Slayer/slayer-v8-64k/tokenizer.json", "Arek/32000/slayer-v1.json", "Arek/32000/slayer-v2.json",
             "Arek/64000/slayer-v1.json", "Arek/64000/slayer-v2.json", "Arek/115200/slayer-v2.json",
             "Arek/128000/slayer-v2.json", "Arek/256000/slayer-v2.json", "Arek/512000/slayer-v2.json",
             "Arek/15000/lektury-fast.json", "Arek/8192/lektury-fast.json", "Arek/4096/lektury-fast.json",
             "Arek/2048/lektury-fast.json", "Arek/2048/lektury-naive.json", "Arek/1024/lektury-fast.json",
             "Arek/1024/lektury-naive.json", "Arek/512/lektury-fast.json", "Arek/512/lektury-naive.json"],
    "GregA": ["GregA/published/v5.2/GregA-v5.2-64k.json", "GregA/published/v5.2/GregA-v5.2-128k.json"],
    "Jakub K.": ["Jakub K./tokenizer_merges.json"],
    "Janek": ["Janek/tokenizer.json"],
    "KasiaMP": ["KasiaMP/wyniki/tokenizer32k.json", "KasiaMP/wyniki/tokenizer z boilerplate.json"],
    "Konrad": ["Konrad/tokenizer.json"],
    "Kuba (starszy)": ["Kuba/tokenizer.json"],
    "dawidm": ["dawidm/PollockBPE/tokenizer.json", "dawidm/vocabs/dynaword-100-novels-pretok_1500.tokenizer.json",
               "dawidm/vocabs/syzyfowe-prace-pretok_5000.tokenizer.json", "dawidm/vocabs/syzyfowe-prace_16000.tokenizer.json",
               "dawidm/vocabs/syzyfowe-prace_5000.tokenizer.json", "dawidm/vocabs/wikinews-pretok_16000.tokenizer.json",
               "dawidm/vocabs/wikinews_16000.tokenizer.json", "dawidm/vocabs/wikinews_5000.tokenizer.json"],
    "maciej": ["maciej/tokenizers/hplt-pl-8k-pl.json", "maciej/tokenizers/hplt-pl-16k-pl.json",
               "maciej/tokenizers/hplt-pl-32k-gpt2.json", "maciej/tokenizers/hplt-pl-32k-pl.json",
               "maciej/tokenizers/hplt-pl-64k-pl.json"],
    "ola": ["ola/diverse_tokenizer.json", "ola/polish_bpe_8k.json", "ola/quo_vadis_tokenizer.json",
            "ola/quo_vadis_tokenizer_4k.json"],
    "patryk": ["patryk/polish_bpe_vocab.json"],
    "ppuzio": ["ppuzio/tokenizers/%s/tokenizer.json" % d for d in (
        "v1-ogniem-10k", "dynaword-10k", "dynaword-14k", "dynaword-14k-220mb", "dynaword-32k", "dynaword-32k-220mb",
        "dynaword-64k-220mb", "dynaword-128k-g220mb-l50mb", "dynaword-128k-g500mb-l50mb", "dynaword-128k-gfull-l50mb")],
}
for autor, paths in _INNE.items():
    for p in paths:
        parts = p.split("/")
        nid = (parts[0].replace(" ", "").replace(".", "") + "/" + "/".join(parts[1:])).replace("/tokenizer.json", "")
        nid = nid.replace(".tokenizer.json", "").replace(".json", "").replace("/", "__").replace(" ", "_")
        K.append(gh(nid, autor, None, MAIN, p, rola="folder w main"))
