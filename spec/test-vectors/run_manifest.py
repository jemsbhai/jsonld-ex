#!/usr/bin/env python3
"""Runner for the @integrity processor-level test manifest.

Executes every case in integrity-manifest.jsonld against both
implementations of jsonld-ex and prints a per-case, per-implementation
pass/fail report:

    python3 run_manifest.py [--skip-js]

Python cases run in-process against the package sources in this
repository (packages/python/src). The Python package ships its security
checks as functions (jsonld_ex.security: is_context_allowed,
verify_integrity) rather than as a loader wrapper, so the Python half of
this runner composes those functions into a PyLD document loader in the
same order the JavaScript package's createSecureDocumentLoader applies
them (spec/security.md section 6): allowlist check before any fetch,
then fetch, then integrity verification over the exact served bytes,
then the parsed document is handed to the engine.

JavaScript cases run through run_manifest_js.mjs, which drives the
package's own createSecureDocumentLoader around a stub base loader. If
the compiled package (packages/js/dist) is missing, this script builds
it with npm first.

No network access is used: a stub loader maps the context URL to
fixture bytes. Exit status is 0 only if every case passes in both
implementations.

Carrier cases (t15 onward) carry the pin in the document: the
@context value is the context URL plus an integrity fragment
(#integrity=<SRI>, w3c/json-ld-bp #82) or query parameter
(?integrity=<SRI>, #96). Both processors pass the full URL, carrier
intact, to the loader, so this runner's loader acts as the
supporting loader those issues describe: split_carrier extracts the
declared pin, the stub serves the bytes for the URL with the carrier
removed (or, for the array case, the bytes a servedContexts map keys
by the full request URL), and verify_integrity checks them
byte-exactly before the parsed document is handed to the engine.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
MANIFEST_PATH = HERE / "integrity-manifest.jsonld"

sys.path.insert(0, str(REPO_ROOT / "packages" / "python" / "src"))

from jsonld_ex.processor import JsonLdEx  # noqa: E402
from jsonld_ex.security import is_context_allowed, verify_integrity  # noqa: E402


def read_fixture(rel: str) -> str:
    return (HERE / rel).read_text(encoding="utf-8")


def read_fixture_json(rel: str):
    return json.loads(read_fixture(rel))


def error_chain_text(err: BaseException) -> str:
    parts = []
    seen = set()
    cur: BaseException | None = err
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(str(cur))
        nxt = None
        details = getattr(cur, "details", None)
        if isinstance(details, dict):
            cause = details.get("cause")
            if isinstance(cause, BaseException):
                nxt = cause
        if nxt is None:
            nxt = cur.__context__
        cur = nxt
    return " | ".join(parts)


def split_carrier(url: str) -> tuple[str, str | None]:
    """Split an integrity carrier off a context URL.

    Returns (fetch_url, declared_integrity_or_None). The fragment
    form is ``#integrity=<SRI>`` (the whole fragment is the carrier);
    the query form is an ``integrity=<SRI>`` parameter among any
    others, which are preserved in the fetch URL. The value is taken
    literally, not form-decoded.
    """
    declared = None
    base, sep, frag = url.partition("#")
    if sep and frag.startswith("integrity="):
        declared = frag[len("integrity="):]
        url = base
    if "?" in url:
        head, _, query = url.partition("?")
        kept = []
        for part in query.split("&"):
            if part.startswith("integrity=") and declared is None:
                declared = part[len("integrity="):]
            else:
                kept.append(part)
        url = head + ("?" + "&".join(kept) if kept else "")
    return url, declared


def make_secure_loader(served_map: dict, integrity: dict | None,
                       allowlist: dict | None, counter: dict):
    """Compose the package's security functions into a PyLD loader.

    Mirrors createSecureDocumentLoader in the JavaScript package:
    allowlist first (no fetch on denial), then fetch, then integrity
    verification over the exact served bytes. The declared pin comes
    from the URL's integrity carrier when present (the loader is the
    supporting loader of json-ld-bp #82/#96), else from the integrity
    map keyed by the full request URL or by the fetch URL.
    """

    def loader(url, options=None):
        if allowlist is not None and not is_context_allowed(url, allowlist):
            raise PermissionError(
                f"Context URL blocked by allowlist: {url}. "
                f"Allowed: {json.dumps(allowlist.get('allowed', []))}"
            )
        counter["n"] += 1
        fetch_url, carrier = split_carrier(url)
        if url in served_map:
            served = served_map[url]
        elif fetch_url in served_map:
            served = served_map[fetch_url]
        else:
            raise ValueError(f"stub loader: no fixture for {url}")
        declared = carrier
        if declared is None and integrity:
            declared = integrity.get(url) or integrity.get(fetch_url)
        if declared is not None:
            # verify_integrity raises ValueError("Invalid integrity
            # string: ...") itself for malformed or unsupported pins.
            if not verify_integrity(served, declared):
                raise ValueError(
                    f"Context integrity verification failed for {url}. "
                    f"Expected: {declared}"
                )
        return {
            "contentType": "application/ld+json",
            "contextUrl": None,
            "documentUrl": url,
            "document": json.loads(served),
        }

    return loader


def run_expansion_python(entry: dict) -> tuple[str, str]:
    opts = entry.get("options", {})
    doc = read_fixture_json(entry["input"])
    if opts.get("servedContexts"):
        served_map = {u: read_fixture(rel)
                      for u, rel in opts["servedContexts"].items()}
    else:
        served_map = {opts["contextUrl"]: read_fixture(opts["servedContext"])}
    counter = {"n": 0}
    loader = make_secure_loader(
        served_map,
        opts.get("integrity"),
        opts.get("allowlist"),
        counter,
    )
    try:
        expanded = JsonLdEx().expand(doc, documentLoader=loader)
    except Exception as err:  # noqa: BLE001 - report any processor error
        if entry.get("expectError"):
            chain = error_chain_text(err)
            if entry["expectError"] not in chain:
                return "fail", f"error chain did not contain {entry['expectError']!r}: {chain[:300]}"
            if "expectFetches" in entry and counter["n"] != entry["expectFetches"]:
                return "fail", f"expected {entry['expectFetches']} stub fetches, saw {counter['n']}"
            return "pass", ""
        return "fail", f"unexpected error: {error_chain_text(err)[:300]}"
    if entry.get("expectError"):
        return "fail", f"expected rejection with {entry['expectError']!r} but expansion succeeded"
    if entry.get("expect"):
        expected = read_fixture_json(entry["expect"])
        if expanded != expected:
            return "fail", f"expansion mismatch: got {expanded!r} expected {expected!r}"
    if "expectFetches" in entry and counter["n"] != entry["expectFetches"]:
        return "fail", f"expected {entry['expectFetches']} stub fetches, saw {counter['n']}"
    return "pass", ""


def run_object_verification_python(entry: dict) -> tuple[str, str]:
    obj = read_fixture_json(entry["input"])
    declared = entry["options"]["declared"]
    try:
        result = verify_integrity(obj, declared)
    except Exception as err:  # noqa: BLE001
        if entry.get("expectError") and entry["expectError"] in str(err):
            return "pass", ""
        return "fail", f"unexpected error: {err}"
    if "expectResult" in entry:
        if result == entry["expectResult"]:
            return "pass", ""
        return "fail", f"verify_integrity returned {result}, expected {entry['expectResult']}"
    return "fail", "object verification case has no expectResult"


def run_python_cases(manifest: dict) -> dict[str, tuple[str, str]]:
    results = {}
    for entry in manifest["sequence"]:
        if entry.get("testClass") == "test:ObjectVerificationTest":
            results[entry["@id"]] = run_object_verification_python(entry)
        else:
            results[entry["@id"]] = run_expansion_python(entry)
    return results


def run_js_cases() -> dict[str, tuple[str, str]]:
    dist_entry = REPO_ROOT / "packages" / "js" / "dist" / "index.js"
    if not dist_entry.exists():
        build = subprocess.run(
            ["npm", "run", "build"],
            cwd=REPO_ROOT / "packages" / "js",
            capture_output=True, text=True,
        )
        if build.returncode != 0:
            return {"*": ("fail", f"npm run build failed: {build.stderr[-400:]}")}
    proc = subprocess.run(
        ["node", str(HERE / "run_manifest_js.mjs"), str(MANIFEST_PATH)],
        capture_output=True, text=True,
    )
    results = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        results[item["id"]] = (item["status"], item.get("detail", ""))
    if not results:
        return {"*": ("fail", f"JS driver produced no results: {proc.stderr[-400:]}")}
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-js", action="store_true",
                        help="run only the Python implementation")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = manifest["sequence"]

    py_results = run_python_cases(manifest)
    js_results = {} if args.skip_js else run_js_cases()
    if "*" in js_results:
        print(f"JavaScript setup failure: {js_results['*'][1]}")
        return 1

    print(f"{'case':<6} {'name':<38} {'python':<7} {'js':<7}")
    print("-" * 62)
    py_pass = js_pass = 0
    failures = []
    for entry in entries:
        cid, name = entry["@id"], entry["name"]
        p_status, p_detail = py_results.get(cid, ("fail", "no result"))
        if args.skip_js:
            j_status, j_detail = "skip", ""
        else:
            j_status, j_detail = js_results.get(cid, ("fail", "no result"))
        py_pass += p_status == "pass"
        js_pass += j_status == "pass"
        print(f"{cid:<6} {name:<38} {p_status:<7} {j_status:<7}")
        if p_status != "pass":
            failures.append(f"  {cid} python: {p_detail}")
        if j_status not in ("pass", "skip"):
            failures.append(f"  {cid} js: {j_detail}")
    print("-" * 62)
    total = len(entries)
    print(f"Python: {py_pass}/{total} passed")
    if not args.skip_js:
        print(f"JavaScript: {js_pass}/{total} passed")
    if failures:
        print("\nFailures:")
        print("\n".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
