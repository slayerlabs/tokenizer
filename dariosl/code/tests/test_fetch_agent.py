"""Domena agentowa w fetch_data: bez sieci."""

from __future__ import annotations

import re

import pytest

from tokenizer_lab import fetch_data as fd
from test_fetch_data import FakeParquet, make_source


def test_zrodla_agentowe_licencje_i_przypiecia():
    assert {s.name for s in fd.AGENT_SOURCES} == {"train_agent_glaive", "train_agent_swe_traj"}
    for s in fd.AGENT_SOURCES:
        assert s.role == "train" and s.group == "agent"
        assert re.fullmatch(r"[0-9a-f]{40}", s.revision)
        assert s.license in {"apache-2.0", "cc-by-4.0"}  # nie NC, nie gated
        assert "nc" not in s.license.lower().split("-")[1:2]
        assert s.text_builder
    assert "APIGen-MT" not in " ".join(s.repo for s in fd.AGENT_SOURCES)


def test_domyslne_zrodla_pilota_bez_zmian():
    assert not any(s.group == "agent" for s in fd.SOURCES)
    assert sum(1 for s in fd.SOURCES if s.role == "train") == 6


def test_parse_mix_i_kwoty():
    mix = fd.parse_mix("pl=35,en=28,code=25,agent=7,math=5")
    assert mix == fd.DEFAULT_MIX
    bases = {s.name: s for s in fd.SOURCES if s.role == "train"} | {s.name: s for s in fd.AGENT_SOURCES}
    q = fd.mix_quotas(20, mix, bases)
    assert abs(sum(q.values()) - 20_000_000) <= len(q)
    assert abs(q["train_agent_glaive"] + q["train_agent_swe_traj"] - 1_400_000) <= 2
    assert abs(q["train_pl_fineweb2"] + q["train_pl_finepdfs_edu"] + q["train_pl_wikipedia"] - 7_000_000) <= 3
    with pytest.raises(ValueError):
        fd.parse_mix("pl=50,en=10")
    with pytest.raises(ValueError):
        fd.parse_mix("pl=35,xx=65")


def test_mix_z_agentem_bez_zrodel_agentowych_to_blad():
    bases = {s.name: s for s in fd.SOURCES if s.role == "train"}
    with pytest.raises(ValueError):
        fd.mix_quotas(20, fd.DEFAULT_MIX, bases)


def test_sanitize_i_render():
    t, n = fd.sanitize_specials("a<|endoftext|>b <|im_start|>x <| nie |> ||")
    assert n == 2 and "<|" not in t.replace("<| nie |>", "")
    assert fd.render_text("glaive", {"system": "S", "chat": "C"}) == "S\n\nC"
    traj = [{"role": "system", "text": None, "system_prompt": "sys"}, {"role": "ai", "text": "ls", "system_prompt": None}]
    assert fd.render_text("swe_traj", {"trajectory": traj}) == "[system]\nsys\n\n[ai]\nls"
    with pytest.raises(ValueError):
        fd.render_text("nieznany", {})


def test_select_docs_dla_zrodla_zlozonego():
    chat = "USER: hej " * 40 + "ASSISTANT: ok <|endoftext|>"
    groups = [{"system": ["SYSTEM: x" * 5] * 4, "chat": [chat] * 4}]
    src = make_source(role="train", group="agent", text_col="chat", text_cols=("system", "chat"),
                      text_builder="glaive", byte_quota=10**9, id_specs=())
    # duplikaty wewnatrz probki treningowej sa pomijane, wiec rozne teksty
    groups[0]["chat"] = [chat + str(i) for i in range(4)]
    sel = fd.select_docs(FakeParquet(groups), src, seed=1)
    assert len(sel.docs) == 4 and sel.specials_replaced == 4
    assert all("<|endoftext|>" not in d["text"] for d in sel.docs)


def test_flagi_cli_nie_dzialaja_z_pilotem(capsys):
    with pytest.raises(SystemExit):
        fd.parse_args(["--with-agent"])
    with pytest.raises(SystemExit):
        fd.parse_args(["--train-sample-id", "1", "--mix", "pl=35,en=28,code=25,agent=7,math=5"])
    a = fd.parse_args(["--train-sample-id", "1", "--train-mb", "20", "--with-agent"])
    assert a.with_agent and a.mix is None


# --- zbior rozwojowy agenta (E-004) ------------------------------------------------------------


def fake_agent_pf(src, n_groups=12):
    groups = []
    for g in range(n_groups):
        if src.text_builder == "glaive":
            chats = [f"USER: g{g}d{i} " * 30 + "ASSISTANT: ok" for i in range(8)]
            groups.append({"system": ["SYSTEM x"] * 8, "chat": chats})
        else:
            traj = [[{"role": "ai", "text": f"g{g}d{i} " * 40, "system_prompt": None}] for i in range(8)]
            groups.append({"trajectory": traj, "instance_id": [f"i{g}_{i}" for i in range(8)],
                           "model_name": ["m"] * 8})
    return FakeParquet(groups)


def test_dev_agenta_z_puli_3_rozlaczny_z_probkami_1_i_2(tmp_path):
    quotas = {"train_agent_glaive": 3000, "train_agent_swe_traj": 3000}
    sels, srcs = fd.select_agent_dev(fake_agent_pf, quotas)
    assert set(sels) == {"dev_agent_glaive", "dev_agent_swe_traj"}
    assert all(s.role == "dev" for s in srcs.values())
    dev_groups = {n: set(s.groups_used) for n, s in sels.items()}
    assert all(dev_groups[n] for n in dev_groups)
    manifest = {"train_samples": {}}
    for sid in (1, 2):
        entry = {"sources": {}}
        for base in fd.AGENT_SOURCES:
            src = fd.sample_source(base, sid, 300, 6000)
            sel = fd.select_sample_docs(fake_agent_pf(src), src, base, sid, 0,
                                        exclude_hashes=frozenset(), exclude_ids=frozenset())
            out = fd.write_selection(src, sel, tmp_path, subdir=f"s{sid}")
            entry["sources"][base.name] = {"row_groups_used": sorted(sel.groups_used), "output": out}
        manifest["train_samples"][f"{sid}-300-agent"] = entry
    dis = fd.check_dev_disjoint(sels, manifest)
    assert dis["disjoint"], dis
    assert dis["train_files_scanned"] == 4 and dis["dev_docs_found_in_train_files"] == 0


def test_dev_wykrywa_wspolna_grupe_i_dokument(tmp_path):
    sels, srcs = fd.select_agent_dev(fake_agent_pf, {"train_agent_glaive": 3000, "train_agent_swe_traj": 3000})
    sel = sels["dev_agent_glaive"]
    p = tmp_path / "t.txt"
    p.write_text(fd.as_txt(sel.docs), encoding="utf-8")
    manifest = {"train_samples": {"x": {"sources": {"train_agent_glaive": {
        "row_groups_used": sorted(sel.groups_used), "output": {"txt": str(p)}}}}}}
    dis = fd.check_dev_disjoint(sels, manifest)
    assert not dis["disjoint"] and dis["shared_row_groups"] and dis["dev_docs_found_in_train_files"] == len(sel.docs)


def test_agent_dev_cli_i_verify_dev(tmp_path):
    assert fd.parse_args(["--agent-dev"]).agent_dev
    with pytest.raises(SystemExit):
        fd.parse_args(["--agent-dev", "--with-agent", "--train-sample-id", "1"])
    sels, srcs = fd.select_agent_dev(fake_agent_pf, {"train_agent_glaive": 3000, "train_agent_swe_traj": 3000})
    docs = [d for s in sels.values() for d in s.docs]
    txt, jl = tmp_path / "agent_dev.txt", tmp_path / "agent_dev.jsonl"
    txt.write_text(fd.as_txt(docs), encoding="utf-8")
    jl.write_text("{}\n", encoding="utf-8")
    manifest = {"sources": [], "dev_sets": {"agent_dev": {"output": {
        "txt": str(txt), "txt_sha256": fd.sha256_file(txt), "jsonl": str(jl), "jsonl_sha256": fd.sha256_file(jl)}}}}
    mp = tmp_path / "m.json"
    import json
    mp.write_text(json.dumps(manifest), encoding="utf-8")
    assert fd.verify(mp) == 0
    jl.write_text("{ }\n", encoding="utf-8")
    assert fd.verify(mp) == 1


def test_dev_usuwa_dokumenty_obecne_w_plikach_treningowych(tmp_path):
    sels, _ = fd.select_agent_dev(fake_agent_pf, {"train_agent_glaive": 3000, "train_agent_swe_traj": 3000})
    sel = sels["dev_agent_glaive"]
    n = len(sel.docs)
    assert n >= 2
    p = tmp_path / "t.txt"
    p.write_text(fd.as_txt(sel.docs[:1]), encoding="utf-8")  # jeden duplikat w treningu
    manifest = {"train_samples": {"x": {"sources": {"train_agent_glaive": {
        "row_groups_used": [], "output": {"txt": str(p)}}}}}}
    assert fd.drop_dev_found_in_train(sels, manifest) == {"dev_agent_glaive": 1, "dev_agent_swe_traj": 0}
    assert len(sel.docs) == n - 1
    assert fd.check_dev_disjoint(sels, manifest)["disjoint"]
