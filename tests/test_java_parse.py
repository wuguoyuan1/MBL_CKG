from java_parse import strip_comments, parse_java, parse_methods, method_signature

SRC = '''
package a.b;
public class Foo extends Bar implements Baz {
    private int field;
    /** javadoc { brace } */
    public int m(String s, int n) {
        int local = n + 1; // trailing
        return local;
    }
    private void helper(int v) { }
}
'''

def test_strip_comments_removes_javadoc_and_line():
    out = strip_comments(SRC)
    assert "javadoc" not in out and "trailing" not in out

def test_parse_methods_lines_and_names():
    ms = parse_methods(SRC, "Foo.java")
    names = {m["name"] for m in ms}
    assert names == {"m", "helper"}
    m = next(x for x in ms if x["name"] == "m")
    assert m["start_line"] == 6          # `public int m` line in SRC (line 5 is the javadoc)
    assert m["end_line"] == 8            # `}` of the return line
    assert m["signature"].startswith("public int m(")

def test_parse_java_returns_none_on_bad_source():
    assert parse_java("class { this is not java") is None

def test_parse_java_returns_none_on_unterminated_comment():
    # javalang's tokenizer raises LexerError here (before the parser runs); the
    # public helper must swallow it so a parse failure is counted, never raised.
    assert parse_java("class C { /* ") is None
    assert parse_methods("class C { /* ", "C.java") == []

def test_method_signature_modifier_order_is_canonical():
    # javalang stores modifiers as a set; the signature must not depend on
    # per-process hash order (PYTHONHASHSEED), so modifiers are sorted.
    ms = parse_methods("class C { public static final int f() { return 0; } }", "C.java")
    f = next(x for x in ms if x["name"] == "f")
    assert f["signature"].startswith("final public static int f(")
