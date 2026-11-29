# `@integrity`: Document-Declared Integrity for JSON-LD Context References

**Author:** Muntaser Syed
**Status:** Explainer published for discussion in the W3C JSON for Linking
Data Community Group, and offered as input to the JSON-LD Working Group's
work on context pinning (w3c/json-ld-syntax issue #422).
**Update (2026-11-26):** the two implementation gaps disclosed in
section 4 were closed the same day; see section 4.
**Update (2026-11-29):** the JSON-LD 1.1 compatibility claim in
section 2.1 was wrong and has been corrected; a conforming 1.1 processor
rejects the reference object form. See section 2.1 and
`spec/security.md` section 7.1.
**Source specification:** jsonld-ex Security Extensions, `spec/security.md`
section 3, with the formal property definition in `spec/vocabulary.md`
section 15.1, in this repository.

## 1. Problem statement

JSON-LD's power derives from remote contexts: a single `@context` URL maps
compact terms to full IRIs, so the meaning of every term in a document is
defined by content the document does not contain. If that content is
substituted in transit, by DNS poisoning, BGP hijacking, or a
man-in-the-middle, the document still parses, still validates, and means
something different. The jsonld-ex security specification's worked example
(`spec/security.md` section 2.1): a context for
`https://payments.example.org/v1` maps `source` to the sender IRI and
`destination` to the recipient IRI; an attacker-served context swaps the
two mappings, and a processor using the poisoned context reads a financial
transfer with sender and recipient reversed. No signature on the document
detects this, because the signature covers the document's bytes, not the
fetched context's meaning. The Verifiable Credentials ecosystem hit the
same wall and answered it for one hard-coded base context only (a fixed
context URL whose content "must have a particular hash"), which does not
generalize to arbitrary contexts.

JSON-LD 1.1 acknowledges the risk class in its Security Considerations and
recommends that implementations "provide mechanisms to limit" context
loading, but it standardizes no mechanism (`spec/security.md` section 8.3).
Every processor therefore implements ad hoc protection, or none. What is
missing is a document-level, interoperable way for an author to say: *this
context reference is only satisfied by content with this digest*, and a
processing rule that makes a mismatch a hard failure rather than a silent
fallback.

## 2. The `@integrity` design (as specified in jsonld-ex)

### 2.1 Syntax and value form

`@integrity` is a keyword used inside a context reference object, next to
the `@id` that names the context URL (`spec/vocabulary.md` section 15.1;
`spec/security.md` section 3.4):

```json
{
  "@context": {
    "@id": "https://schema.org/",
    "@integrity": "sha256-n4bQgYhMfWWaL+qgxVrQFaO/TxsrC4Is0V1sFbDwCgg="
  }
}
```

*(Example as given in `spec/vocabulary.md` section 15.1 and
`spec/security.md` section 3.4; the hash value is the spec's illustrative
example.)*

The value is a single string in the Subresource Integrity format,
`algorithm-base64hash`, deliberately identical to SRI's: `algorithm` is
one of `sha256`, `sha384`, `sha512` (all three MUST be supported; `sha256`
is RECOMMENDED as default), and `base64hash` is the Base64 encoding
(standard alphabet, with padding) of the digest (`spec/security.md`
sections 3.1-3.2). SRI tooling for computing hashes can be reused
unchanged (`spec/security.md` section 8.1). One divergence from SRI is
explicit in the spec: SRI permits multiple space-separated hashes per
resource; `@integrity` carries a single hash per context reference.

Within an extended processor, the reference object form works in the
context positions given in `spec/security.md` section 3.4, including as
an element of a context array:

```json
{
  "@context": [
    {
      "@id": "https://schema.org/",
      "@integrity": "sha256-n4bQgYhMfWWaL+qgxVrQFaO/TxsrC4Is0V1sFbDwCgg="
    },
    {
      "@id": "https://example.org/custom-context",
      "@integrity": "sha384-OLBgp1GsljhM2TJ+sbHjaiH9txEUvgdDTAzHv2P24donTt6/529l+9Ua0vFImLlb"
    }
  ]
}
```

A plain JSON-LD 1.1 processor that does not implement the extension does
not degrade gracefully on this form: it rejects the document with a
`keyword redefinition` error, because `@id` is a keyword appearing in a
context definition position (verified against jsonld.js 9.0.0 on
2026-11-29; `spec/security.md` section 7.1, as corrected). The form
therefore requires an extended processor, or a future JSON-LD processing
rule that recognizes reference objects before term definition. Adoption
is incremental among extended processors: an author can pin one context
at a time (section 7.3). This correction was prompted by review on
w3c/json-ld-syntax issue #422.

### 2.2 What it binds, and what it does not

`@integrity` binds **context content only**: the digest is over the
retrieved context document. It is not a document-integrity or
data-integrity mechanism, and this proposal does not present it as one.
For precision: jsonld-ex's vocabulary also defines a separate property,
`@contentHash` (`spec/vocabulary.md` section 4.3, IRI
`https://w3id.org/jsonld-ex/contentHash`), which carries the same
`algorithm-base64` format on a value object to hash source content. That
property has a format definition but no verification processing model, and
it is **not** part of this proposal. The proposal is scoped to context
references, which is where the chartered WG interest lies (section 3
below).

### 2.3 Computing and verifying

Computing a hash (`spec/security.md` section 3.3): if the context is a
string, hash it as-is (UTF-8); if it is a JSON object, serialize it first
with canonical key ordering (keys sorted lexicographically), then hash and
Base64-encode, returning `algorithm-base64hash`. A convenience function,
`integrity_context(url, content, algorithm)`, produces the
`{"@id", "@integrity"}` reference object (section 3.7).

Verification (`spec/security.md` section 3.5): split the declared string
on the first `-`; reject if it does not yield exactly two parts or the
algorithm is unsupported; compute the hash of the retrieved context
content with the declared algorithm; the context MAY be used only if the
computed and declared strings are equal.

### 2.4 Failure behavior: fail-closed

When `@integrity` is declared (`spec/security.md` section 3.6;
`spec/vocabulary.md` section 15.1 processing rules):

- a mismatch means the processor MUST reject the context;
- the processor MUST NOT fall back to using the context without
  verification;
- the processor MUST NOT silently ignore the `@integrity` keyword;
- a failure SHOULD produce an error naming the expected and computed
  hashes, so an intentional context update by its publisher is
  distinguishable from an attack during diagnosis.

### 2.5 Interaction with the context allowlist

The same specification defines a processor-side context allowlist
(`spec/security.md` section 4): exact URLs (`allowed`), wildcard patterns
(`patterns`, with `*` and `?`), and a `block_remote_contexts` mode that
rejects all remote contexts. Enforcement is opt-in and open-by-default:
with no allowlist configured, all contexts are permitted, preserving
JSON-LD 1.1 behavior (section 4.4). Allowlists are processor
configuration, not document syntax, so they are separable from this
proposal; they are included here because the spec defines a single
processing order when the mechanisms combine (section 6): **allowlist
check before any fetch, then integrity verification of the fetched
content, then resource-limit enforcement, then standard processing.** For
CG purposes the ask can be split: `@integrity` as the document feature,
the allowlist as processor-behavior guidance (a note), if the group
prefers.

## 3. Relationship to the Working Group's chartered work

**The charter.** The JSON-LD WG charter (2026) puts "improved context
retrieval methods for greater clarity and stability" in scope, including
"the exploration of options such as the addition of a hash fragment to be
used with the application/ld+json media type responses." That mechanism
is **response-side**: the hash travels with the media type response,
asserted by the server serving the context.

**Issue #422** (w3c/json-ld-syntax, "Allow JSON-LD documents to 'pin'
their @contexts and @imports," 2023-11-14) asks for the document-side
capability: because a signature over a document's bytes cannot fix the
meaning of a context fetched later, documents should be able to pin their
contexts, and it names Subresource Integrity as the design model to draw
on. It records that the VC base-context hash is a one-off not grounded in
the JSON-LD algorithms, which "just say to dereference the @context's
values without this hash check."

**Issue #108** (w3c/json-ld-syntax, "Consider context by reference with
metadata," 2018-12-14) is the long-standing request for context references
that carry metadata; the discussion considered hashlink as a candidate
mechanism. `@integrity`'s reference object is an instance of exactly this
pattern: `@id` plus a metadata member.

**Where the designs converge.** Same problem (context substitution
silently changes document meaning), same threat model, same chosen
primitive (an SRI-format digest), same scope (contexts and imported
contexts, not document data).

**Where `@integrity` differs, precisely.**

1. *Locus of the assertion.* The charter's hash fragment is asserted by
   the context's server in a response. `@integrity` is asserted by the
   document author at the point of reference. These answer different
   trust questions: a response-side hash tells you the bytes are what the
   server sent; a document-side pin tells you the bytes are what the
   author intended, including when the context is served by a mirror, a
   CDN, a cache, or an archive whose responses carry no such metadata.
2. *Completeness.* The charter text is exploratory and #422 is a feature
   request; neither specifies an algorithm. `@integrity` is a complete,
   implemented processing model: string format and algorithm set
   (section 2.1), hash computation including the object-serialization
   rule (section 2.3), verification steps, and fail-closed failure
   semantics (section 2.4).
3. *Coupling to source control.* Because the pin lives in the document,
   it composes with processor-side allowlists in a defined order
   (section 2.5); a response-side fragment has no equivalent interaction
   to specify.

**Position of this explainer.** `@integrity` is offered as a worked
answer to issue #422 and as the document-declared complement to the
charter's response-side hash fragment exploration: if the WG adopts a
response-side hash fragment, the document-side pin is the natural
companion (a processor can check a served fragment against the author's
pin), and if it does not, the pin stands alone. Either way the CG work is
input to the WG item, not a duplicate of it.

## 4. Implementation and test evidence

Two implementations of the same spec exist in the jsonld-ex repository:

- **Python** (reference implementation): `jsonld_ex.security` in
  `packages/python/src/jsonld_ex/security.py`: `compute_integrity`,
  `verify_integrity`, `integrity_context`, plus `is_context_allowed` and
  `enforce_resource_limits` for the companion mechanisms. The processor
  package re-exports the integrity functions at top level
  (`packages/python/src/jsonld_ex/__init__.py`).
- **JavaScript/TypeScript**: `packages/js/src/extensions/security.ts`:
  `computeIntegrity`, `verifyIntegrity`, `integrityContext`,
  `isContextAllowed`, `enforceResourceLimits`, plus
  `createSecureDocumentLoader`; `@integrity` is a registered keyword
  (`packages/js/src/keywords.ts`, `KEYWORD_INTEGRITY`) and the functions
  are exposed on the JS processor (`packages/js/src/processor.ts`).

A secondary consumer already exists: the transport specifications derive
HTTP/CoAP ETags from `@integrity` values for conditional requests
(`spec/transport.md` sections 482, 525, 534;
`packages/python/src/jsonld_ex/coap.py`).

**Test evidence, stated plainly.** The Python suite is real:
`packages/python/tests/test_security.py` carries 29 test methods across
five classes (compute, verify, integrity-context construction, allowlist,
resource limits), including tamper-detection, malformed-string, and
unsupported-algorithm cases. When this explainer was first published
(2026-11-26), the evidence beyond the Python suite was thinner in two
specific ways: there were no JS security tests, and the JS
`computeIntegrity` serialized object contexts with plain `JSON.stringify`
(insertion order) where Python hashes after sorted-key serialization
(`json.dumps(..., sort_keys=True)`, per spec section 3.3), so the two
implementations could produce different hashes for the same logical
object context. **Both gaps were closed on 2026-11-26** (jsonld-ex
commit 8430e38):

1. The JS implementation now serializes object contexts byte-identically
   to the Python rule (sorted keys, the same separators and string
   escaping), and a JS security suite
   (`packages/js/src/__tests__/security.test.ts`, 38 tests) exercises
   `computeIntegrity` / `verifyIntegrity` / `integrityContext`.
2. A shared machine-readable vector file
   (`spec/test-vectors/integrity-vectors.json`, 23 cases: string and
   object contexts across all three algorithms, tamper negatives, and
   error cases), generated from the Python reference implementation, is
   checked against both implementations. One residual limitation is
   documented: JavaScript numbers cannot distinguish an integer-valued
   float (`1.0`) from an integer (`1`), so such values hash as integers.

**What a WG-grade public test suite still requires** (the CR currency is
two independent interoperable implementations per feature plus an open
test suite):

- Processor-level cases in the JSON-LD test-suite manifest style used by
  the WG's existing suites are now published alongside the vector file
  (`spec/test-vectors/integrity-manifest.jsonld`, 14 cases: a document, a
  stubbed fetched context, a declared pin, and an expected outcome,
  including allowlist permitted and denied decisions, so failures are
  attributable to the verification step). A dual-implementation runner
  passes 14 of 14 against both the Python and JavaScript implementations.
  Extending the unit vector file with allowlist decisions as (URL, config)
  pairs remains open.
- Publication as a standalone public repository under an open license,
  referenced from this explainer, so the suite is citable by the WG
  independently of the jsonld-ex repo.

## 5. Open questions for CG discussion

1. **Hash input for object contexts.** Sorted-key `JSON.stringify`-style
   serialization is not a canonicalization standard. Should object
   contexts be hashed over a real canonical form (e.g., JCS, RFC 8785),
   or should `@integrity` be specified over retrieved bytes only, with
   inline contexts hashed over their serialized form as written?
2. **One hash or many.** SRI allows multiple space-separated hashes
   (algorithm agility, graceful rotation). `@integrity` specifies one.
   Should the CG version adopt SRI's multiplicity, and if so what is the
   downgrade policy when several algorithms are offered?
3. **Precedence when both mechanisms exist.** If a context response
   carries the charter's hash fragment and the document carries an
   `@integrity` pin, and they disagree, which governs, and is
   disagreement itself an error, or does the document pin simply win?
4. **Error identity.** JSON-LD's API has a defined error vocabulary. A
   verification failure needs a named error (and a decision on whether
   allowlist denial and integrity failure are the same error class or
   distinct ones) before the behavior can be testable at processor level.
5. **Caching interaction.** Processors cache contexts by URL. Two
   documents pinning the same URL to different digests (e.g., across a
   legitimate context update) create a cache conflict: should the cache
   key become (URL, digest), and what does a processor do with a cached
   copy that fails a new document's pin?
6. **Scope of the companion mechanisms.** Are the allowlist and resource
   limits in scope for the same CG report as processor guidance, or
   should `@integrity` travel alone and leave them as implementation
   practice?
