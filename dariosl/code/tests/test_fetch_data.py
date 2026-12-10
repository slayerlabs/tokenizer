"""Testy fetch_data bez sieci: atrapy plikow parquet (row groups, paczki)."""

from __future__ import annotations

import json
import random

from tokenizer_lab import fetch_data as fd


class FakeBatch:
    def __init__(self, cols: dict[str, list]):
        self.cols = cols

    def column(self, name: str):
        return FakeColumn(self.cols[name])


class FakeColumn:
    def __init__(self, values: list):
        self.values = values

    def to_pylist(self) -> list:
        return list(self.values)


class FakeParquet:
    """Udaje pyarrow.parquet.ParquetFile: lista grup wierszy, kazda to slownik kolumn."""

    def __init__(self, groups: list[dict[str, list]]):
        self.groups = groups
        self.num_row_groups = len(groups)
        self.read_order: list[int] = []

    def iter_batches(self, batch_size: int, row_groups: list[int], columns: list[str]):
        for g in row_groups:
            self.read_order.append(g)
            data = self.groups[g]
            n = len(data[columns[0]])
            for i in range(0, n, batch_size):
                yield FakeBatch({c: data[c][i : i + batch_size] for c in columns})


def doc(tag: str, n: int = 300) -> str:
    return (tag + " ") * (n // (len(tag) + 1) + 1)


def make_source(**kw) -> fd.Source:
    base = dict(
        name="x", role="test", group="pl", repo="o/r", revision="a" * 40, path="p.parquet",
        text_col="text", language="pl", license="mit", license_source="test",
        id_specs=(("id",),),
    )
    base.update(kw)
    return fd.Source(**base)


def make_pf(n_groups: int = 5, per_group: int = 10) -> FakeParquet:
    groups = []
    for g in range(n_groups):
        rows = [doc(f"g{g}d{i}") for i in range(per_group)]
        groups.append({"text": rows, "id": [f"g{g}d{i}" for i in range(per_group)]})
    return FakeParquet(groups)


def test_kolejnosc_grup_jak_w_harnessie():
    """Grupy tasowane Random(7) - ta sama permutacja co w upstream."""
    pf = make_pf()
    fd.select_docs(pf, make_source(n_docs=3), seed=7)
    expected = list(range(5))
    random.Random(7).shuffle(expected)
    assert pf.read_order[0] == expected[0]


def test_test_obcina_do_n_i_stopuje_po_paczce():
    pf = make_pf(n_groups=5, per_group=10)
    sel = fd.select_docs(pf, make_source(n_docs=15), seed=7)
    assert len(sel.docs) == 15
    assert sel.row_groups_read == 2  # 10 + 10 >= 15, wiecej grup nie czytamy


def test_filtr_dlugosci_ostre_nierownosci():
    texts = ["a" * 200, "a" * 201, "a" * 59999, "a" * 60000, "", None]
    pf = FakeParquet([{"text": texts, "id": list("123456")}])
    sel = fd.select_docs(pf, make_source(n_docs=10), seed=7)
    assert [len(d["text"]) for d in sel.docs] == [201, 59999]


def test_batch_przekracza_n_ale_wynik_obciety():
    # jedna grupa 400 dokumentow, paczki po 200: po 1. paczce jest 200 >= N=150
    pf = FakeParquet([{"text": [doc(f"d{i}") for i in range(400)], "id": [str(i) for i in range(400)]}])
    sel = fd.select_docs(pf, make_source(n_docs=150), seed=7)
    assert len(sel.docs) == 150


def test_trening_limit_bajtow_i_wykluczenia():
    pf = make_pf(n_groups=3, per_group=10)
    all_docs = [d for g in pf.groups for d in g["text"]]
    excluded = frozenset(fd.text_hash(t) for t in all_docs[:5])
    src = make_source(role="train", n_docs=None, byte_quota=2000)
    sel = fd.select_docs(pf, src, seed=11, exclude_hashes=excluded)
    got = {d["text"] for d in sel.docs}
    assert not got & set(all_docs[:5])
    assert fd.doc_bytes(sel.docs) >= 2000
    # zatrzymanie zaraz po przekroczeniu limitu (o najwyzej jeden dokument)
    assert fd.doc_bytes(sel.docs[:-1]) < 2000
    assert sel.dropped_excluded >= 0


def test_trening_pomija_duplikaty_w_probce():
    t = doc("same")
    pf = FakeParquet([{"text": [t, t, t, doc("other")], "id": list("abcd")}])
    sel = fd.select_docs(pf, make_source(role="train", n_docs=None, byte_quota=10**6), seed=11)
    assert len(sel.docs) == 2


def test_identyfikatory_zlozone_i_licencja():
    pf = FakeParquet([{
        "content": [doc("c1"), doc("c2")], "repo_name": ["r1", "r2"], "path": ["a.py", "b.py"],
        "hash": ["h1", "h2"], "license": ["mit", "gpl-3.0"],
    }])
    src = make_source(text_col="content", id_specs=(("hash",), ("repo_name", "path")), tally_col="license", n_docs=5)
    sel = fd.select_docs(pf, src, seed=7)
    assert sel.docs[0]["ids"] == {"hash": "h1", "repo_name+path": "r1|a.py"}
    assert [d["lic"] for d in sel.docs] == ["mit", "gpl-3.0"]


def test_rozlacznosc_wykrywa_wspolny_tekst_i_id():
    test_src = make_source(name="t", role="test")
    train_src = make_source(name="r", role="train", path="other.parquet")
    by_name = {"t": test_src, "r": train_src}
    t = fd.Selection(docs=[{"text": doc("A"), "ids": {"id": "1"}, "lic": None}])
    ok = fd.Selection(docs=[{"text": doc("B"), "ids": {"id": "2"}, "lic": None}])
    assert fd.disjointness({"t": t}, {"r": ok}, by_name)["disjoint"] is True
    same_text = fd.Selection(docs=[{"text": doc("A"), "ids": {"id": "9"}, "lic": None}])
    rep = fd.disjointness({"t": t}, {"r": same_text}, by_name)
    assert rep["shared_text_sha256"] == 1 and rep["disjoint"] is False
    same_id = fd.Selection(docs=[{"text": doc("C"), "ids": {"id": "1"}, "lic": None}])
    rep = fd.disjointness({"t": t}, {"r": same_id}, by_name)
    assert rep["shared_ids"] == 1 and rep["disjoint"] is False


def test_ten_sam_plik_w_tescie_i_treningu_nie_jest_rozlaczny():
    a = make_source(name="t", role="test")
    b = make_source(name="r", role="train")  # ta sama sciezka
    t = fd.Selection(docs=[{"text": doc("A"), "ids": {"id": "1"}, "lic": None}])
    r = fd.Selection(docs=[{"text": doc("B"), "ids": {"id": "2"}, "lic": None}])
    assert fd.disjointness({"t": t}, {"r": r}, {"t": a, "r": b})["disjoint"] is False


def test_zapis_i_weryfikacja_manifestu(tmp_path):
    src = make_source(name="mini")
    sel = fd.select_docs(make_pf(2, 5), src, seed=7)
    out = fd.write_selection(src, sel, tmp_path)
    assert out["txt_sha256"] == fd.sha256_file(tmp_path / "test" / "mini.txt")
    # kazdy dokument konczy sie nowa linia
    assert (tmp_path / "test" / "mini.txt").read_text().count("\n") == len(sel.docs)
    manifest = fd.build_manifest({"mini": sel}, {}, {"mini": out}, {"mini": {"path": "p"}}, {"mini": src})
    mp = tmp_path / "manifest.json"
    mp.write_text(json.dumps(manifest))
    # manifest wskazuje sciezki bezwzgledne tmp, wiec verify przechodzi
    assert fd.verify(mp) == 0
    (tmp_path / "test" / "mini.txt").write_text("zmiana", encoding="utf-8")
    assert fd.verify(mp) == 1


def test_zrodla_testowe_i_treningowe_nie_dziela_pliku():
    tests = {(s.repo, s.path) for s in fd.SOURCES if s.role == "test"}
    trains = {(s.repo, s.path) for s in fd.SOURCES if s.role == "train"}
    assert not tests & trains
    assert len(fd.SOURCES) == 13


def test_manifest_bez_polpauz_i_pelnych_commitow():
    for s in fd.SOURCES:
        assert len(s.revision) == 40 and set(s.revision) <= set("0123456789abcdef"), s.name
        for field_value in (s.license, s.license_source, s.revision_note):
            assert chr(0x2013) not in field_value and chr(0x2014) not in field_value


def test_trening_pomija_dokument_o_identyfikatorze_z_testu():
    """Ten sam URL z innym tekstem (inny crawl) tez jest wykluczany."""
    pf = FakeParquet([{"text": [doc("a"), doc("b"), doc("c")], "url": ["u1", "u2", "u3"]}])
    src = make_source(role="train", n_docs=None, byte_quota=10**6, id_specs=(("url",),))
    excl = frozenset({(src.repo, "url", "u2")})
    sel = fd.select_docs(pf, src, seed=11, exclude_ids=excl)
    assert [d["ids"]["url"] for d in sel.docs] == ["u1", "u3"] or {d["ids"]["url"] for d in sel.docs} == {"u1", "u3"}
    assert sel.dropped_excluded == 1


# ---- dodatkowe probki treningowe (id 1-3) ----

def test_pule_rozlaczne_z_proba_0_i_miedzy_soba():
    n, used0 = 100, 7
    order = list(range(n))
    random.Random(fd.SHUFFLE_SEED_TRAIN).shuffle(order)
    sample0 = set(order[:used0])
    pools = [fd.sample_pool(n, used0, k) for k in fd.SAMPLE_IDS]
    for p in pools:
        assert not set(p) & sample0
        assert len(p) in (31, 32)  # 93 grup / 3
    assert len(set().union(*map(set, pools))) == sum(map(len, pools)) == n - used0


def test_pule_sa_powtarzalne_i_zle_id_to_blad():
    assert fd.sample_pool(50, 3, 2) == fd.sample_pool(50, 3, 2)
    assert fd.sample_pool(50, 3, 1) != fd.sample_pool(50, 3, 2)
    try:
        fd.sample_pool(50, 3, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("id 0 nie jest probka dodatkowa")


def test_select_docs_z_gotowa_kolejnoscia_grup():
    pf = make_pf(n_groups=5, per_group=10)
    src = make_source(role="train", n_docs=None, byte_quota=10**6)
    sel = fd.select_docs(pf, src, seed=11, groups=[3, 1])
    assert pf.read_order == [3, 1] and sel.groups_used == [3, 1]


def test_probka_dodatkowa_nie_czyta_grup_probki_0():
    pf = make_pf(n_groups=20, per_group=10)
    base = make_source(role="train", n_docs=None, byte_quota=3000)
    src = fd.sample_source(base, 1, 300)
    sel = fd.select_sample_docs(pf, src, base, 1, 4, exclude_hashes=frozenset(), exclude_ids=frozenset())
    order = list(range(20))
    random.Random(fd.SHUFFLE_SEED_TRAIN).shuffle(order)
    assert not set(sel.groups_used) & set(order[:4])
    assert fd.doc_bytes(sel.docs) >= 3000


def test_skalowanie_limitu_i_inny_plik_dla_kodu():
    base = make_source(role="train", n_docs=None, byte_quota=75_000_000, path="a/0000.parquet",
                       alt_path_template="a/{n:04d}.parquet")
    assert fd.sample_source(base, 2, 1000).byte_quota == 250_000_000
    assert fd.sample_source(base, 2, 300).byte_quota == 75_000_000
    assert fd.sample_source(base, 2, 300).path == "a/0002.parquet"
    code = next(s for s in fd.SOURCES if s.name == "train_code_python")
    assert fd.sample_source(code, 1, 300).path == "default/partial-train/0001.parquet"
    assert sum(fd.scaled_quota(s.byte_quota, 1000) for s in fd.SOURCES if s.role == "train") == 1_000_000_000


def test_probka_dodatkowa_pomija_dokumenty_z_testu():
    pf = make_pf(n_groups=10, per_group=10)
    base = make_source(role="train", n_docs=None, byte_quota=10**6)
    src = fd.sample_source(base, 1, 300)
    pool = fd.sample_pool(10, 2, 1)
    blocked = pf.groups[pool[0]]["text"][0]
    sel = fd.select_sample_docs(pf, src, base, 1, 2, exclude_hashes=frozenset({fd.text_hash(blocked)}),
                                exclude_ids=frozenset())
    assert blocked not in {d["text"] for d in sel.docs} and sel.dropped_excluded == 1


def test_cli_train_mb_tylko_z_id_dodatkowym():
    import pytest
    with pytest.raises(SystemExit):
        fd.parse_args(["--train-mb", "500"])
    a = fd.parse_args(["--train-sample-id", "2", "--train-mb", "1000"])
    assert (a.train_sample_id, a.train_mb) == (2, 1000)
    assert fd.parse_args([]).train_sample_id == 0


def test_wpis_manifestu_probki_i_verify(tmp_path):
    base = make_source(name="s", role="train", n_docs=None, byte_quota=2000)
    src = fd.sample_source(base, 1, 300)
    sel = fd.select_sample_docs(make_pf(8, 5), src, base, 1, 2, exclude_hashes=frozenset(), exclude_ids=frozenset())
    out = fd.write_selection(src, sel, tmp_path, subdir=fd.sample_dir_name(1, 300))
    assert (tmp_path / "train-1-300" / "s.txt").is_file()
    entry = fd.build_sample_entry(1, 300, {"s": sel}, {"s": out}, {"s": {"path": "p"}}, {"s": src}, {"s": base},
                                  {"s": 2}, {"disjoint": True})
    assert entry["sources"]["s"]["shortfall_bytes"] == 0 and entry["dir"] == "train-1-300"
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps({"sources": [], "train_samples": {"1-300": entry}}))
    assert fd.verify(mp) == 0
    (tmp_path / "train-1-300" / "s.txt").write_text("x", encoding="utf-8")
    assert fd.verify(mp) == 1
