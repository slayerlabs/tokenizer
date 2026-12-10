"""Testy czesci offline fetch_eval7: kwoty mieszanek, prefiksy, synteza, rozlacznosc, odczyt JSONL z U+2028."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from tokenizer_lab import fetch_eval7 as fe
from tokenizer_lab.fetch_data import text_hash


def test_full_shares_sumuje_sie_do_100_i_zachowuje_proporcje_v01():
    s = fe.full_shares({"eu": 10, "chat": 5, "notation": 10})
    assert abs(sum(s.values()) - 100) < 1e-9
    assert abs(s["pl"] / s["en"] - 35 / 28) < 1e-9 and abs(s["pl"] - 26.25) < 1e-9
    assert fe.full_shares({})["pl"] == 35
    with pytest.raises(ValueError):
        fe.full_shares({"eu": 60, "chat": 40, "notation": 5})


def test_parse_mix_odrzuca_nieznane_grupy():
    assert fe.parse_mix("eu=10,notation=15") == {"eu": 10.0, "notation": 15.0}
    with pytest.raises(ValueError):
        fe.parse_mix("pl=10")


def test_plan_mix_kwoty_sumuja_sie_do_celu_bez_niedoboru():
    plan = fe.plan_mix(fe.full_shares({"eu": 10, "chat": 5, "notation": 10}), 1000.0, None)
    plan.pop("_group_shortfall")
    assert abs(sum(p["quota"] for p in plan.values()) - 1e9) < 100
    assert abs(sum(p["quota"] for p in plan.values() if p["group"] == "notation") - 1e8) < 20
    assert all(p["shortfall"] == 0 for p in plan.values())
    assert plan["train_eu_deu"]["quota"] == plan["train_eu_slk"]["quota"]


def test_plan_mix_niedobor_puli_idzie_do_rodzenstwa():
    avail = {c.pool_name: 10**12 for c in fe.components()}
    avail["train_notation_json"] = 1_000_000
    plan = fe.plan_mix(fe.full_shares({"notation": 10}), 1000.0, {**avail, **{n: 10**12 for g in fe.OLD_GROUPS.values() for n in g}})
    gs = plan.pop("_group_shortfall")
    assert plan["train_notation_json"]["quota"] == 1_000_000
    assert plan["train_notation_json"]["shortfall"] > 0
    assert gs["notation"] == 0
    assert abs(sum(p["quota"] for p in plan.values() if p["group"] == "notation") - 1e8) < 20


def test_plan_mix_niedobor_calej_grupy_jest_raportowany():
    avail = {c.pool_name: 1000 for c in fe.components()}
    avail.update({n: 10**12 for g in fe.OLD_GROUPS.values() for n in g})
    plan = fe.plan_mix(fe.full_shares({"chat": 5}), 1000.0, avail)
    assert plan["_group_shortfall"]["chat"] > 0


def test_grid_needs_bierze_maksimum_po_wariantach():
    grid = {"base_mix": {"eu": 10, "chat": 5, "notation": 10}, "defaults": {"mb": 1000},
            "variants": [{"name": "K0", "data": "v01"}, {"name": "V1"}, {"name": "N20", "mix": {"notation": 20}}, {"name": "C0", "mix": {"chat": 0}}]}
    need = fe.grid_needs(grid, 1000)
    assert abs(need["train_notation_json"] - 0.2 * 1e9 * 17 / 100) < 100
    assert abs(need["train_eu_deu"] - 0.10 * 1e9 / 8) < 100
    assert abs(need["train_chat_ultrachat"] - 0.05 * 1e9 * 0.6) < 100


def test_cut_prefix_konczy_na_koncu_linii(tmp_path):
    src = tmp_path / "s.txt"
    src.write_bytes(b"aaaa\nbbbbbb\ncc\n")
    dst = tmp_path / "d.txt"
    n = fe.cut_prefix(src, dst, 7)
    assert dst.read_bytes() == b"aaaa\nbbbbbb\n" and n == 12
    assert fe.cut_prefix(src, dst, 10**6) == 15 and dst.read_bytes() == src.read_bytes()
    assert fe.cut_prefix(src, dst, 7) == 12  # deterministycznie


def test_prefiks_mniejszej_mieszanki_jest_prefiksem_wiekszej(tmp_path):
    k0, pool = tmp_path / "k0", tmp_path / "pool"
    k0.mkdir(); pool.mkdir()
    rng = random.Random(0)
    for g in fe.OLD_GROUPS.values():
        for n in g:
            (k0 / f"{n}.txt").write_text("".join(f"{n} linia {rng.random()}\n" for _ in range(4000)))
    for c in fe.components():
        (pool / f"{c.pool_name}.txt").write_text("".join(f"{c.name} wiersz {rng.random()}\n" for _ in range(4000)))
    a = fe.run_mix("A", {"eu": 10, "chat": 5, "notation": 10}, 1.0, k0, pool, tmp_path / "A")
    b = fe.run_mix("B", {"eu": 10, "chat": 5, "notation": 15}, 1.0, k0, pool, tmp_path / "B")
    assert 0.9e6 < a["bytes_total"] < 1.1e6
    for n in ("train_notation_json", "train_pl_fineweb2", "train_eu_deu"):
        fa, fb = (tmp_path / "A" / f"{n}.txt").read_bytes(), (tmp_path / "B" / f"{n}.txt").read_bytes()
        small, big = sorted([fa, fb], key=len)
        assert big.startswith(small)
    assert b["share_pct_actual"]["notation"] > a["share_pct_actual"]["notation"]


def test_nazwy_plikow_nowych_domen_nie_lapia_sie_na_wzorzec_pl():
    import re
    from tokenizer_lab.superbpe import DEFAULT_PL_PATTERN
    rx = re.compile(DEFAULT_PL_PATTERN)
    for c in fe.components():
        assert not rx.search(c.pool_name), c.pool_name
    assert rx.search("train_pl_fineweb2")


def test_iban_syntetyczny_ma_poprawna_sume():
    rng = random.Random(3)
    for _ in range(50):
        assert fe.iban_valid(fe.iban_pl(rng))


def test_synteza_deterministyczna_i_dev_trening_rozlaczne():
    c = fe.comp_by_name()["notation_synth"]
    def take(role, n=200):
        it = fe.stream_synth(c, role, 0)
        return [next(it)[0] for _ in range(n)]
    assert take("dev") == take("dev")
    dev, tr = take("dev"), take("train")
    assert not {text_hash(x) for x in dev} & {text_hash(x) for x in tr}
    lines = {l for d in dev for l in d.split("\n")}
    assert not lines & {l for d in tr for l in d.split("\n") if len(l) > 40}


def test_jsonl_lines_dzieli_tylko_po_n_nie_po_u2028(tmp_path):
    p = tmp_path / "x.jsonl"
    docs = ["a b", "c\x85d", "e\x0cf", "g"]
    p.write_text("".join(json.dumps({"text": d}, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8")
    got = [json.loads(l)["text"] for l in fe.jsonl_lines(p)]
    assert got == docs


def test_oasst_watki_wedlug_rankingu():
    rows = [
        {"message_id": "r", "parent_id": None, "text": "pytanie", "role": "prompter", "rank": None, "deleted": False, "review_result": True, "message_tree_id": "T"},
        {"message_id": "a1", "parent_id": "r", "text": "gorsza", "role": "assistant", "rank": 1, "deleted": False, "review_result": True, "message_tree_id": "T"},
        {"message_id": "a0", "parent_id": "r", "text": "lepsza", "role": "assistant", "rank": 0, "deleted": False, "review_result": True, "message_tree_id": "T"},
        {"message_id": "p", "parent_id": "a0", "text": "dalej", "role": "prompter", "rank": 0, "deleted": False, "review_result": True, "message_tree_id": "T"},
    ]
    out = list(fe.oasst_threads(rows, 1))
    assert out == [("user\npytanie\nassistant\nlepsza\nuser\ndalej\n", "T#1")]
    assert len(list(fe.oasst_threads(rows, 3))) == 2


def test_regex_z_plikow_pythona():
    assert fe.REGEX_LINE.search("    m = re.match(r'\\A([A-Za-z_0-9]+)=(.*)\\Z', line)")
    assert not fe.REGEX_LINE.search("print('x')")


def test_sanityzacja_tokenow_specjalnych_w_pick():
    out = fe.pick([("abc <|im_start|> " + "x" * 300, "1")], n_docs=1, byte_quota=None, min_chars=10)
    assert "<|" not in out.docs[0] and out.specials_replaced == 1


def test_pick_odrzuca_dokumenty_z_dev_i_duplikaty():
    t = "x" * 300
    out = fe.pick([(t, "1"), (t + "y", "2"), (t + "y", "3")], n_docs=None, byte_quota=None, exclude=frozenset({text_hash(t)}))
    assert len(out.docs) == 1 and out.dropped_dev_dup == 1


def test_run_check_wykrywa_wspolne_linie_i_przepuszcza_rozlaczne(tmp_path):
    dev, tr = tmp_path / "dev", tmp_path / "tr"
    dev.mkdir(); tr.mkdir()
    long = "To jest dosc dluga linia tekstu uzywana do testu nakladania danych " * 2
    (dev / "d.jsonl").write_text(json.dumps({"text": long + "\ninna linia krotka\n" + "unikalna " * 30}) + "\n")
    (tr / "a.txt").write_text("zupelnie inna tresc " * 20 + "\n")
    assert fe.run_check([dev], [tr])["disjoint"]
    (tr / "b.txt").write_text(long + "\n")
    res = fe.run_check([dev], [tr], max_shared_frac=0.1)
    assert res["shared_long_lines"] == 1 and not res["disjoint"]


def test_skladniki_maja_licencje_i_rewizje_przypiete():
    for c in fe.components():
        assert c.license and c.revision and "nc" not in c.license.lower().split("-")
        assert c.dev != c.train or c.kind in ("fw2",), c.name
    ws = {g: sum(c.weight for c in fe.axis_comps(g)) for g in ("eu", "chat", "notation")}
    assert abs(ws["notation"] - 100) < 1e-9 and abs(ws["chat"] - 100) < 1e-9


def test_compare_dev_manifests():
    ref = {"dev_sets": {"a": {"jsonl": {"sha256": "1"}, "txt": {"sha256": "2"}}, "b": {"jsonl": {"sha256": "3"}, "txt": {"sha256": "4"}}}}
    same = json.loads(json.dumps(ref))
    assert fe.compare_dev_manifests(same, ref)["identical"]
    same["dev_sets"]["b"]["txt"]["sha256"] = "x"
    del same["dev_sets"]["a"]
    res = fe.compare_dev_manifests(same, ref)
    assert not res["identical"] and set(res["mismatch"]) == {"a", "b"}


def test_grid_needs_ze_zmierzonym_niedoborem_zwieksza_potrzeby_rodzenstwa():
    grid = {"base_mix": {"notation": 20}, "variants": [{"name": "N20"}]}
    plain = fe.grid_needs(grid, 1000)
    avail = {c.pool_name: 10**12 for c in fe.components()}
    avail["train_notation_dockerfile"] = 10_000
    avail["train_notation_csv"] = 10_000
    need = fe.grid_needs(grid, 1000, avail)
    assert need["train_notation_dockerfile"] == 10_000
    assert need["train_notation_json"] > plain["train_notation_json"]
    assert abs(sum(v for k, v in need.items() if k.startswith("train_notation")) - 0.2 * 1e9) < 1000


def test_run_pools_dociaga_rodzenstwo_gdy_male_zrodlo_jest_wyczerpane(tmp_path, monkeypatch):
    calls = []

    def fake_build(c, role, *, byte_quota, n_docs, exclude=frozenset()):
        calls.append((c.pool_name, byte_quota))
        cap = 5_000 if c.name == "notation_csv" else 10**9
        n = min(byte_quota, cap)
        return fe.Picked(docs=["x" * 1000 for _ in range(n // 1000)], ids=["i"] * (n // 1000), bytes_utf8=n // 1000 * 1000)

    monkeypatch.setattr(fe, "build_comp", fake_build)
    grid = {"base_mix": {"notation": 20}, "variants": [{"name": "N20"}]}
    dev = tmp_path / "dev"
    dev.mkdir()
    needs = fe.grid_needs(grid, 10)  # 10 MB
    meta = fe.run_pools(tmp_path / "pool", needs, [dev], only=["train_notation_csv", "train_notation_json"],
                        regrid=lambda av: fe.grid_needs(grid, 10, av))
    assert meta["train_notation_csv"]["exhausted"] and meta["train_notation_csv"]["bytes_utf8"] == 5000
    json_calls = [q for n, q in calls if n == "train_notation_json"]
    assert len(json_calls) >= 1


def test_run_mix_zglasza_niedobor_grupy(tmp_path):
    k0, pool = tmp_path / "k0", tmp_path / "pool"
    k0.mkdir(); pool.mkdir()
    for g in fe.OLD_GROUPS.values():
        for n in g:
            (k0 / f"{n}.txt").write_text("a\n" * 200_000)
    for c in fe.components():
        (pool / f"{c.pool_name}.txt").write_text("b\n" * (50 if c.group == "chat" else 200_000))
    info = fe.run_mix("C", {"eu": 10, "chat": 5, "notation": 10}, 1.0, k0, pool, tmp_path / "C")
    assert info["group_shortfall_bytes"].get("chat", 0) > 0
    assert "chat" in info["share_deviation_over_0_5pp"]
