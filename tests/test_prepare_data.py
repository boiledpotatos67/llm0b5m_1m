# Tests for prepare_data's local parquet reading, hub path parsing and clean exit.
import pathlib
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from llm0b_0m.prepare_data import documents, fetch, hub_path

root = pathlib.Path(__file__).resolve().parents[1]


def write(path, n, start=0):
    texts = [f"doc {i} " + "word " * (i % 7) for i in range(start, start + n)]
    pq.write_table(pa.table({"text": texts, "id": list(range(n))}), path, row_group_size=500)
    return texts


def test_documents_keep_order_across_row_groups_and_files(tmp_path):
    a = write(tmp_path / "a.parquet", 1200)
    b = write(tmp_path / "b.parquet", 300, start=1200)
    assert list(documents([str(tmp_path / "a.parquet"), str(tmp_path / "b.parquet")], "text")) == a + b


def test_hub_path():
    assert hub_path("hf://datasets/HuggingFaceFW/fineweb-edu@abc123/sample/10BT/000_00000.parquet") == \
        ("HuggingFaceFW/fineweb-edu", "abc123", "sample/10BT/000_00000.parquet")
    assert hub_path("hf://datasets/org/name/data/train-0.parquet") == ("org/name", None, "data/train-0.parquet")
    assert hub_path("hf://datasets/org/name@refs%2Fconvert%2Fparquet/default/train/0000.parquet") == \
        ("org/name", "refs/convert/parquet", "default/train/0000.parquet")


def test_local_paths_pass_through():
    assert hub_path("/tmp/x.parquet") is None
    assert fetch("/tmp/x.parquet") == "/tmp/x.parquet"


def test_stopping_mid_file_exits_promptly(tmp_path):
    write(tmp_path / "big.parquet", 20000)
    code = ("import itertools, sys; from llm0b_0m.prepare_data import documents; "
            "d = documents([sys.argv[1]], 'text'); print(len(list(itertools.islice(d, 10))))")
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "big.parquet")],
                       cwd=root, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "10", r.stderr
