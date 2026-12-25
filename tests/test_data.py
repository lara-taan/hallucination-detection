"""Check the data loading and download verification helpers."""

from scripts.download_data import git_sha1
from src.data import load_jsonl, span_matches_text


def test_git_sha1_matches_git():
    # Known value: the output of `git hash-object` for a file containing "hello\n".
    assert git_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_load_jsonl_reads_one_object_per_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"id": "1"}\n{"id": "2"}\n', encoding="utf-8")
    assert load_jsonl(path) == [{"id": "1"}, {"id": "2"}]


def test_span_matches_text_detects_shifted_offsets():
    label = {"start": 4, "end": 7, "text": "cat"}
    assert span_matches_text("The cat sat", label)
    assert not span_matches_text("A cat sat", label)
