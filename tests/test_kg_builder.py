import os
from config import Config
from kg_builder import KnowledgeGraphBuilder, build_graph_from_sources

def _sources():
    base = os.path.join(os.path.dirname(__file__), "fixtures", "kg_src")
    return [(f, open(os.path.join(base, f), encoding="utf-8").read())
            for f in ("Pkg.java", "Other.java")]

def test_entities_and_relations():
    kg = build_graph_from_sources(_sources())
    types = {n["type"] for n in kg["nodes"]}
    assert {"Package", "Class", "Method", "Parameter", "Variable", "Comment"} <= types
    rels = {t[1] for t in kg["triples"]}
    assert {"hasClass","hasMethod","Extend","hasVariable",
            "hasParameter","MethodCall","hasComment"} <= rels

def test_method_carries_location_and_signature():
    kg = build_graph_from_sources(_sources())
    m = next(n for n in kg["nodes"] if n["type"]=="Method" and ".m(" in n["name"])
    assert m["file"] == "Pkg.java" and m["start_line"] > 0 and m["end_line"] >= m["start_line"]
    assert "m(" in m["signature"]

def test_cross_file_methodcall_resolves():
    kg = build_graph_from_sources(_sources())
    # m() in Pkg.java calls helper() defined in Other.java
    call_rels = [t for t in kg["triples"] if t[1]=="MethodCall"]
    assert call_rels, "expected a MethodCall edge"

def test_parse_failure_is_counted_not_raised():
    kg = build_graph_from_sources([("Bad.java", "class { not java")])
    assert kg["stats"]["parse_failures"] == 1
    assert kg["nodes"] == []

# --- R10: precision-first MethodCall resolution -----------------------------
# Two different classes define the same (name, arity); a call whose receiver
# cannot be resolved must NOT produce any MethodCall edge.
_AMBIG_A = """
package q;
public class C1 {
    public void dup(int v) { }
}
"""
_AMBIG_B = """
package q;
public class C2 {
    public void dup(int v) { }
    public void caller(int x) { dup(x); }
}
"""

def test_ambiguous_call_emits_no_edge():
    kg = build_graph_from_sources([("C1.java", _AMBIG_A), ("C2.java", _AMBIG_B)])
    assert [t for t in kg["triples"] if t[1] == "MethodCall"] == []
    assert kg["stats"]["ambiguous_calls"] == 1

_RECV_A = """
package q;
public class C1 {
    public void dup(int v) { }
}
"""
_RECV_B = """
package q;
public class C2 {
    public void dup(int v) { }
    public void caller(int x) {
        C1 c = null;
        c.dup(x);
    }
}
"""

def test_receiver_type_narrows_to_single_candidate():
    kg = build_graph_from_sources([("C1.java", _RECV_A), ("C2.java", _RECV_B)])
    names = {n["id"]: n["name"] for n in kg["nodes"]}
    calls = [t for t in kg["triples"] if t[1] == "MethodCall"]
    assert len(calls) == 1
    assert names[calls[0][0]] == "q.C2.caller(int)"
    assert names[calls[0][2]] == "q.C1.dup(int)"
    assert kg["stats"]["ambiguous_calls"] == 0

