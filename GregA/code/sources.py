"""Pinned upstream revisions and selection constants of corpus v3 (shared by download.py, build_v3.py, stats_v3.py)."""

FW_REPO, FW_REV = "HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9"  # same revision as fineweb2_pl
FW_LANGS = ("deu_Latn", "spa_Latn", "fra_Latn", "ita_Latn", "ces_Latn", "ukr_Cyrl", "nld_Latn")
FW_TRAIN_CHARS = 150_000_000  # per language, train only (val rows come from the same row groups), first row groups of train/000_00000.parquet
FW_TEST_CHARS = 10_000_000  # per language, first row groups of the official test/000_00000.parquet
FW_VAL_PER_MILLE = 10  # blake2b-64 of "val:fineweb2_other:<url>" mod 1000 below 10 -> val

STACK_REPO, STACK_REV = "common-pile/stackv2_edu_filtered", "c354dbe88469a1153e97c6a63ac50591849654de"
# first shard of each language range in the verified shard map (from the dataset's shard list)
STACK_SHARDS = {"md": 0, "c": 18, "cpp": 20, "go": 34, "java": 38, "js": 50, "py": 73, "rs": 86, "sh": 87, "ts": 91}
STACK_TRAIN_CHARS = 100_000_000  # per language, train only
STACK_TEST_CHARS = 5_000_000  # per language
STACK_VAL_PER_MILLE, STACK_TEST_PER_MILLE = 10, 5  # by repository: [0, 10) val, [10, 15) test_id

MCP_REPO, MCP_REV = "AgenticResourceDiscovery/verified-mcp-tools", "8356c9079b9ac3229ff7acc0b02287644109afc2"
MCP_VAL_PER_MILLE, MCP_TEST_PER_MILLE = 50, 50  # by server: [0, 50) val, [50, 100) test_id
