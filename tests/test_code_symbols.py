"""Unit tests for pure-Python multi-language symbol & call-site extraction."""
from __future__ import annotations

from core.code_kb.symbols import (
    extract_file_symbols,
    extract_symbols_from_chunks,
    strip_comments_and_strings,
)


def test_python_ast_extracts_defs_exports_routes_and_excludes_self_recursion():
    src = (
        "__all__ = ['public_worker']\r\n"
        "import os\r\n"
        "FLAG = os.environ.get('RETRIEVAL_SPECIAL_FLAG')\r\n"
        "\r\n"
        "@router.post('/api/code/custom')\r\n"
        "def custom_endpoint():\r\n"
        "    return helper_called_inside()\r\n"
        "\r\n"
        "def helper_called_inside():\r\n"
        "    return 42\r\n"
        "\r\n"
        "def lonely_recursive(n):\r\n"
        "    if n <= 0:\r\n"
        "        return 0\r\n"
        "    return lonely_recursive(n - 1)\r\n"
        "\r\n"
        "def public_worker():\r\n"
        "    return 1\r\n"
        "\r\n"
        "def fetch_value(mapping):\r\n"
        "    return mapping.get('k')\r\n"
        "\r\n"
        "def get(x):\r\n"
        "    return x\r\n"
    )
    syms = extract_file_symbols(src, language="python", path="app/mod.py")
    by_name = {d.name: d for d in syms.definitions}

    assert syms.exports == frozenset({"public_worker"})
    assert "/api/code/custom" in syms.routes
    assert "RETRIEVAL_SPECIAL_FLAG" in syms.config_keys
    assert by_name["custom_endpoint"].is_entrypoint is True
    assert by_name["public_worker"].is_exported is True
    assert syms.has_same_file_reference(by_name["helper_called_inside"]) is True
    # Pure self-recursion inside its own body must NOT count as an external reference.
    assert syms.has_same_file_reference(by_name["lonely_recursive"]) is False
    # `mapping.get('k')` must NOT rescue a top-level `def get(x)`!
    assert syms.has_same_file_reference(by_name["get"]) is False


def test_python_syntax_error_falls_back_cleanly():
    broken = "def valid_part():\n    return 1\n\ndef broken_sig(:\n    pass\n"
    syms = extract_file_symbols(broken, language="python", path="partial.py")
    names = {d.name for d in syms.definitions}
    assert "valid_part" in names


def test_rust_lifetimes_and_raw_strings_do_not_corrupt_defs_or_refs():
    src = """
    pub(crate) fn compute_attention<'a, 'b>(q: &'a [f32], k: &'b [f32]) -> &'a str {
        let raw = r#"fn fake_inside_raw() {}"#;
        let ch = 'x';
        let esc = '\\n';
        helper_kernel(q, k);
        "ok"
    }

    fn helper_kernel(q: &[f32], k: &[f32]) -> f32 {
        let s: &'static str = "done";
        0.0
    }
    """
    syms = extract_file_symbols(src, language="rust", path="src/attn.rs")
    by_name = {d.name: d for d in syms.definitions}
    assert "compute_attention" in by_name
    assert "helper_kernel" in by_name
    assert "fake_inside_raw" not in by_name
    assert syms.has_same_file_reference(by_name["helper_kernel"]) is True


def test_cpp_and_cuda_digit_separators_namespaces_and_multiline_global():
    src = """
    namespace kernels {
    template <typename T>
    __global__ void
    fused_turboquant_gemv(const T* x, T* y) {
        int limit = 1'000'000;
        // fake_comment_fn();
        internal_warp_reduce(x, limit);
    }

    __device__ static float internal_warp_reduce(const float* x, int n) {
        if (n > 0) { return x[0]; }
        return 0.0f;
    }
    } // namespace kernels
    """
    syms = extract_file_symbols(src, language="cuda", path="csrc/gemv.cu")
    by_name = {d.name: d for d in syms.definitions}
    assert "fused_turboquant_gemv" in by_name
    assert by_name["fused_turboquant_gemv"].is_entrypoint is True
    assert "internal_warp_reduce" in by_name
    assert syms.has_same_file_reference(by_name["internal_warp_reduce"]) is True
    assert "if" not in by_name


def test_js_ts_template_interpolation_and_regex_with_double_slash():
    src = """
    export function formatUrl(host: string): string {
        const re = /https?:\\/\\//g;
        return `${normalizeHost(host)}/api`;
    }

    function normalizeHost(h: string): string {
        return h.trim();
    }

    const unusedArrowHelper = (x: number) => x + 1;
    """
    stripped = strip_comments_and_strings(src, "typescript")
    assert "normalizeHost" in stripped
    syms = extract_file_symbols(src, language="typescript", path="src/net.ts")
    by_name = {d.name: d for d in syms.definitions}
    assert by_name["formatUrl"].is_exported is True
    assert "normalizeHost" in by_name
    assert "unusedArrowHelper" in by_name
    assert syms.has_same_file_reference(by_name["normalizeHost"]) is True
    assert syms.has_same_file_reference(by_name["unusedArrowHelper"]) is False


def test_go_and_java_declarations():
    go_src = """
    package server

    type RateLimiter struct {}

    func (s *RateLimiter) AllowRequest[T any](x T) bool {
        return checkQuota()
    }

    func checkQuota() bool { return true }
    """
    go_syms = extract_file_symbols(go_src, language="go", path="pkg/limit.go")
    go_by_name = {d.name: d for d in go_syms.definitions}
    assert "RateLimiter" in go_by_name and go_by_name["RateLimiter"].is_exported
    assert "AllowRequest" in go_by_name and go_by_name["AllowRequest"].kind == "method"
    assert "checkQuota" in go_by_name
    assert go_syms.has_same_file_reference(go_by_name["checkQuota"]) is True

    java_src = """
    public class VectorEngine {
        public static void main(String[] args) {
            runPipeline();
        }
        private final int runPipeline() {
            return 1;
        }
    }
    """
    java_syms = extract_file_symbols(java_src, language="java", path="VectorEngine.java")
    java_names = {d.name for d in java_syms.definitions}
    assert "VectorEngine" in java_names
    assert "main" in java_names
    assert "runPipeline" in java_names
    assert "static" not in java_names
    assert "final" not in java_names


def test_extract_symbols_from_chunks_preserves_line_numbers():
    chunks = [
        (1, 3, 0, "def alpha_func():\n    return beta_func()"),
        (10, 12, 0, "def beta_func():\n    return 7"),
    ]
    syms = extract_symbols_from_chunks(chunks, language="python", path="a.py")
    by_name = {d.name: d for d in syms.definitions}
    assert by_name["alpha_func"].start_line == 1
    assert by_name["beta_func"].start_line == 10
    assert syms.has_same_file_reference(by_name["beta_func"]) is True


def test_symbols_linear_time_on_pathological_and_minified_inputs():
    import time

    t0 = time.perf_counter()
    extract_file_symbols("a" * 2000 + ")" + ".b" * 1000, language="javascript", path="bad.js")
    assert time.perf_counter() - t0 < 0.5

    t1 = time.perf_counter()
    minified_js = "const x = " + "a:1, " * 12000 + "b;"
    extract_file_symbols(minified_js, language="javascript", path="bundle.min.js")
    assert time.perf_counter() - t1 < 0.5

    t2 = time.perf_counter()
    cpp_line = "const static inline unsigned long " * 40 + "foo;"
    extract_file_symbols(cpp_line, language="cpp", path="weird.cpp")
    assert time.perf_counter() - t2 < 0.5


def test_inline_braces_in_ts_and_go_signatures_keep_true_multiline_span():
    ts_src = (
        "export function renderCard({ title, body }: { title: string; body: string }) {\n"
        "  const a = title.trim();\n"
        "  const b = body.trim();\n"
        "  return a + b;\n"
        "}\n"
    )
    ts_syms = extract_file_symbols(ts_src, language="typescript", path="card.ts")
    card = next(d for d in ts_syms.definitions if d.name == "renderCard")
    assert card.start_line == 1 and card.end_line == 5

    go_src = (
        "func ProcessItem(v interface{}) error {\n"
        "    if v == nil {\n"
        "        return nil\n"
        "    }\n"
        "    return nil\n"
        "}\n"
    )
    go_syms = extract_file_symbols(go_src, language="go", path="proc.go")
    proc = next(d for d in go_syms.definitions if d.name == "ProcessItem")
    assert proc.start_line == 1 and proc.end_line == 6

    # Multi-line Prettier React destructuring & Go multi-line struct param
    react_src = (
        "export function Card(\n"
        "  {\n"
        "    title,\n"
        "  }: Props,\n"
        ") {\n"
        "  const x = title.trim();\n"
        "  return x;\n"
        "}\n"
    )
    react_syms = extract_file_symbols(react_src, language="typescript", path="Card.tsx")
    card2 = next(d for d in react_syms.definitions if d.name == "Card")
    assert card2.start_line == 1 and card2.end_line == 8

    go_multi = (
        "func HandleStruct(x struct {\n"
        "    A int\n"
        "}) {\n"
        "    _ = x.A\n"
        "}\n"
    )
    go_m_syms = extract_file_symbols(go_multi, language="go", path="m.go")
    hs = next(d for d in go_m_syms.definitions if d.name == "HandleStruct")
    assert hs.start_line == 1 and hs.end_line == 5

    # Single-line arrow with destructured params + `;` must NOT swallow next function!
    arrow_src = (
        "const fn = ({ a }: Props) => a + 1;\n"
        "export function caller() {\n"
        "  return fn({ a: 1 });\n"
        "}\n"
    )
    arrow_syms = extract_file_symbols(arrow_src, language="typescript", path="arrow.ts")
    fn_def = next(d for d in arrow_syms.definitions if d.name == "fn")
    assert fn_def.start_line == 1 and fn_def.end_line == 1
    assert arrow_syms.has_same_file_reference(fn_def) is True

    # Unbalanced `(` inside JSX text must NOT leak into subsequent components!
    jsx_src = (
        "export function sadFace() {\n"
        "  return <p>:(</p>;\n"
        "}\n"
        "export function laterComponent() {\n"
        "  const a = 1;\n"
        "  const b = 2;\n"
        "  return a + b;\n"
        "}\n"
    )
    jsx_syms = extract_file_symbols(jsx_src, language="typescript", path="Sad.tsx")
    later = next(d for d in jsx_syms.definitions if d.name == "laterComponent")
    assert later.start_line == 4 and later.end_line == 8

    # Multi-line TS inline object-type params & nested `{...}` & Allman `{` must keep true span!
    ts_inline_type = (
        "export function renderOpts(opts: {\n"
        "  a: string;\n"
        "  b: number;\n"
        "}) {\n"
        "  const x = opts.a;\n"
        "  return x;\n"
        "}\n"
    )
    ro = next(d for d in extract_file_symbols(ts_inline_type, language="typescript", path="o.ts").definitions if d.name == "renderOpts")
    assert ro.start_line == 1 and ro.end_line == 7

    ts_nested_param = (
        "export function renderMeta(\n"
        "  props: {\n"
        "    meta: { id: string; },\n"
        "  },\n"
        ") {\n"
        "  return props.meta.id;\n"
        "}\n"
    )
    rm = next(d for d in extract_file_symbols(ts_nested_param, language="typescript", path="m.ts").definitions if d.name == "renderMeta")
    assert rm.start_line == 1 and rm.end_line == 7

    ts_allman = (
        "export function renderAllman({ title, body }: { title: string; body: string })\n"
        "{\n"
        "  return title + body;\n"
        "}\n"
    )
    ra = next(d for d in extract_file_symbols(ts_allman, language="typescript", path="a.ts").definitions if d.name == "renderAllman")
    assert ra.start_line == 1 and ra.end_line == 4

    ts_ret_obj = (
        "export function k2(): {\n"
        "  a: string;\n"
        "} {\n"
        "  return { a: '' };\n"
        "}\n"
    )
    rk = next(d for d in extract_file_symbols(ts_ret_obj, language="typescript", path="k2.ts").definitions if d.name == "k2")
    assert rk.start_line == 1 and rk.end_line == 5

    # Strict whitelist MUST NOT chain across `} impl A {` or `} export default {`!
    rs_no_chain = "struct A {\n  x: i32,\n} impl A {\n  fn f(&self) {}\n}\n"
    ra_rs = next(d for d in extract_file_symbols(rs_no_chain, language="rust", path="a.rs").definitions if d.name == "A")
    assert ra_rs.start_line == 1 and ra_rs.end_line == 3

    ts_no_chain = "export function f() {\n  return 1;\n} export default {\n  a: 1,\n};\n"
    rf_ts = next(d for d in extract_file_symbols(ts_no_chain, language="typescript", path="f.ts").definitions if d.name == "f")
    assert rf_ts.start_line == 1 and rf_ts.end_line == 3
