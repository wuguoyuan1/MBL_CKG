import os, pytest
from config import Config

def test_load_reports_reads_xml():
    from run import load_reports
    reps = load_reports(Config())
    assert len(reps) == 593
    assert all(r["files"] for r in reps)
    assert sum(1 for r in reps if r["result"].strip()) == 395

def test_load_reports_tolerates_invalid_xml_bytes():
    # SWT.xml / Eclipse_Platform_UI.xml carry stray NUL/control bytes inside code
    # snippets; the loader must strip them and still return every row.
    from run import load_reports
    assert len(load_reports(Config("SWT"))) == 4151
    assert len(load_reports(Config("Eclipse_Platform_UI"))) == 6495

def test_missing_artifact_message(tmp_path):
    from run import require_artifact
    with pytest.raises(FileNotFoundError) as e:
        require_artifact(str(tmp_path/"nope.json"), "kg")
    assert "--stage kg" in str(e.value)


def test_restrict_ranking_keeps_only_report_files_and_preserves_order():
    from run import restrict_ranking
    # method ids 10,11,12 live in Foo.java/Bar.java; 20,21 in other files.
    basenames = {10: "foo.java", 11: "bar.java", 12: "foo.java",
                 20: "baz.java", 21: "qux.java"}
    ranking = [(20, 0.9), (10, 0.8), (21, 0.7), (11, 0.6), (12, 0.5)]
    # dataset paths may carry a different module prefix than the graph's file
    report = {"files": "weaver/src/p/Foo.java\nweaver/src/p/Bar.java\n"}
    kept = restrict_ranking(ranking, basenames, report)
    assert [m for m, _ in kept] == [10, 11, 12]   # order preserved


def test_restrict_ranking_empty_file_list_returns_full_ranking():
    from run import restrict_ranking
    basenames = {10: "foo.java", 20: "baz.java"}
    ranking = [(20, 0.9), (10, 0.8)]
    # no file list at all -> full ranking, never an empty one
    assert restrict_ranking(ranking, basenames, {"files": ""}) == ranking
