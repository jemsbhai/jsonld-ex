# @integrity test vectors and processor-level manifest

This directory holds the shared test material for the `@integrity`
context pinning mechanism specified in
[spec/security.md](../security.md) sections 3, 4, and 6.

## Contents

- `integrity-vectors.json`: unit-level vectors for the hash functions
  themselves (compute, verify, and error cases), generated from the
  Python reference implementation and checked by both implementations.
- `integrity-manifest.jsonld`: processor-level cases in the W3C JSON-LD
  test-suite manifest style. Each case pairs an input document with a
  stubbed fetched context, a declared pin, and an expected outcome
  (successful expansion, or rejection attributable to a named step).
- `fixtures/`: the input documents, the served context and its
  variants, and the expected expansion output. Fixtures are minimal
  and self-contained.
- `run_manifest.py`: the runner. Executes every manifest case against
  both implementations and prints a per-case, per-implementation
  report.
- `run_manifest_js.mjs`: the JavaScript driver, invoked by the runner
  (it can also be run directly with node).

## Running the manifest

Prerequisites: a Python environment with the jsonld-ex Python package's
dependencies installed (PyLD in particular), and Node with the JS
package's dependencies installed (`npm install` in `packages/js`). If
the compiled JS package (`packages/js/dist`) is missing, the runner
builds it with `npm run build` first.

```sh
python3 spec/test-vectors/run_manifest.py            # both implementations
python3 spec/test-vectors/run_manifest.py --skip-js  # Python only
node spec/test-vectors/run_manifest_js.mjs           # JavaScript only
```

Exit status is 0 only if every case passes in both implementations.
No network access is used or permitted at test time: each runner maps
the context URL to fixture bytes through a stub document loader.

## Design notes

**How the pin reaches the processor.** In the manifest, the declared
pin travels as processor configuration: an integrity map from context
URL to integrity string, given in the case's `options`. That is how
both implementations receive pins today. The JavaScript package takes
the map as the third argument of `createSecureDocumentLoader`
(`packages/js/src/extensions/security.ts`), the loader the `JsonLdEx`
processor installs. The Python package ships the same checks as
functions (`jsonld_ex.security`: `is_context_allowed`,
`verify_integrity`), so the Python half of the runner composes those
functions into a PyLD document loader in the same order the JavaScript
loader applies them (spec/security.md section 6): allowlist check
before any fetch, then fetch, then integrity verification.

Neither implementation parses the in-document reference object form
(`{"@id": ..., "@integrity": ...}` in a `@context` position) during
expansion. A JSON-LD 1.1 processor rejects that form outright
(spec/security.md section 7.1, verified against jsonld.js 9.0.0). An
extended processor that defines the form would read exactly the values
the integrity map carries in these cases, so the behavior under test
is the same either way; only the delivery channel differs.

**Byte-exact verification.** A pin covers the retrieved bytes, not a
canonicalization of them. The manifest therefore includes a
whitespace-only variant and a key-reordered variant of the served
context: both parse to the same JSON value as the pinned context, and
both must be rejected. Object contexts are the exception by design
(spec/security.md section 3.3 step 1): when a context is supplied as
an object, the digest is computed over its canonical serialization.

**Inline object contexts.** The two object-verification cases run
through each implementation's verify function, because neither
processor applies pins to inline contexts during expansion. They
cover the object-serialization path (correct digest accepted, wrong
digest rejected) at the level the implementations support today.

**URL-carried pins (fragment and query forms).** Cases t15 onward
carry the pin in the document itself, in the two forms under
discussion in the W3C JSON-LD Community Group: an integrity fragment
(`#integrity=<SRI string>`, w3c/json-ld-bp issue #82) and an
integrity query parameter (`?integrity=<SRI string>`, issue #96).
These are the cases offered on those threads on 2026-12-02. Both
processors pass the full URL, carrier intact, to the document loader
(verified 2026-12-01 against jsonld.js 9.0.0 and PyLD), so each
runner's loader acts as the supporting loader the issues describe:
it extracts the declared pin from the carrier, fetches the bytes
for the URL with the carrier removed, and verifies byte-exactly
before expansion, in the same section 6 order as the configuration
cases. The carrier value is taken literally from the URL, not
form-decoded. The JavaScript package's `createSecureDocumentLoader`
needs no runner-side extraction: it keys its integrity map by the
exact URL it receives, so a map entry keyed by the full carrier URL
verifies natively; the Python runner extracts the carrier value
explicitly because its composed loader receives pins as a map.

The fragment set mirrors the reference-object cases: valid pin,
tampered bytes, whitespace-only change, unsupported algorithm, and
array pinning. The array case (t19) puts two fragment variants of
one base URL in a single `@context` array and serves different
bytes for each through a `servedContexts` map in the case's
`options`, keyed by the full request URL; both pins verify against
their own bytes and both contexts apply, so the two pins are not
conflated. The query set mirrors the same behaviours: valid pin,
tampered bytes, whitespace-only change, a well-formed but wrong
digest (the value retained from the original reference, per the
redirect consideration in #96/#95), and an unsupported algorithm.

**Error attribution.** Both underlying engines wrap loader errors in
a generic dereferencing failure. Negative cases therefore name an
`expectError` substring that must appear in the processor's error
chain (the root cause), so a rejection is attributable to the
integrity or allowlist step rather than to fetching in general. The
allowlist case additionally asserts `expectFetches: 0`: the allowlist
check runs before any fetch, per the section 6 processing order, so
the stub loader must never be called.

**Allowlist field names.** The manifest writes allowlist
configuration with the spec's field names (`allowed`, `patterns`,
`block_remote_contexts`, per spec/security.md section 4.1). The
Python functions read those names directly; the JavaScript driver
translates `block_remote_contexts` to the camelCase field the JS
configuration object uses.

**JavaScript driver mechanics.** The security behavior under test
lives in `createSecureDocumentLoader`. The driver wraps a stub base
loader with it and hands the result to jsonld.js, the same engine the
`JsonLdEx` processor delegates to. jsonld.js is loaded through
`createRequire` because its package entry is CommonJS and the
compiled processor module's namespace import of it does not resolve
under plain Node ESM; composing the loader and the engine directly
avoids that without changing any package code.

**Fixture digests.** Every digest in the manifest was computed by the
Python reference implementation over the exact fixture bytes (or, for
the object cases, over the canonical serialization of the fixture
object). Recompute after any fixture edit, or the positive cases will
fail by design.
