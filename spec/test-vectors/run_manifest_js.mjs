/**
 * JavaScript driver for the @integrity processor-level test manifest.
 *
 * Invoked by run_manifest.py; may also be run directly:
 *   node run_manifest_js.mjs [path-to-manifest]
 * Prints one JSON object per manifest case to stdout:
 *   {"id": "#t01", "name": "...", "status": "pass"|"fail", "detail": "..."}
 *
 * The security behavior under test lives in the jsonld-ex package's own
 * createSecureDocumentLoader (packages/js/src/extensions/security.ts),
 * which is the loader the JsonLdEx processor installs. This driver wraps
 * a stub base loader with it and hands the result to jsonld.js, the same
 * engine the processor delegates to. jsonld.js is loaded through
 * createRequire because its package entry is CommonJS; the compiled
 * processor module's namespace import of it does not resolve under
 * plain Node ESM, so the driver composes loader and engine directly.
 *
 * No network access: the stub base loader serves fixture bytes only.
 */
import { readFileSync } from 'fs';
import { dirname, resolve } from 'path';
import { fileURLToPath, pathToFileURL } from 'url';
import { createRequire } from 'module';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, '..', '..');
const jsPkgDir = resolve(repoRoot, 'packages', 'js');

const require = createRequire(resolve(jsPkgDir, 'package.json'));
const jsonld = require('jsonld');

const distEntry = resolve(jsPkgDir, 'dist', 'index.js');
let security;
try {
  security = await import(pathToFileURL(distEntry).href);
} catch (e) {
  console.log(JSON.stringify({ id: '*', name: 'setup', status: 'fail', detail: `cannot import ${distEntry}: ${e.message}. Build the JS package first (npm run build in packages/js).` }));
  process.exit(2);
}
const { createSecureDocumentLoader, verifyIntegrity } = security;

const manifestPath = process.argv[2] ? resolve(process.argv[2]) : resolve(here, 'integrity-manifest.jsonld');
const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
const manifestDir = dirname(manifestPath);

const readFixture = (rel) => readFileSync(resolve(manifestDir, rel), 'utf8');
const readFixtureJson = (rel) => JSON.parse(readFixture(rel));

function deepEqual(a, b) {
  if (a === b) return true;
  if (typeof a !== typeof b || a === null || b === null) return false;
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    return a.every((item, i) => deepEqual(item, b[i]));
  }
  if (typeof a === 'object') {
    const ka = Object.keys(a).sort();
    const kb = Object.keys(b).sort();
    if (!deepEqual(ka, kb)) return false;
    return ka.every((k) => deepEqual(a[k], b[k]));
  }
  return false;
}

function errorChainText(err) {
  const parts = [];
  let cur = err;
  const seen = new Set();
  while (cur && !seen.has(cur)) {
    seen.add(cur);
    parts.push(cur.message ? String(cur.message) : String(cur));
    cur = cur.details && cur.details.cause ? cur.details.cause : cur.cause;
  }
  return parts.join(' | ');
}

// The manifest writes allowlist configuration in the spec's field names
// (spec/security.md section 4.1); the JS configuration object spells one
// field in camelCase. Translate here so the manifest stays neutral.
function toJsAllowlist(cfg) {
  if (!cfg) return {};
  return {
    allowed: cfg.allowed ?? [],
    patterns: cfg.patterns ?? [],
    blockRemoteContexts: cfg.block_remote_contexts ?? false,
  };
}

// Carrier cases (t15 onward) carry the pin in the document URL:
// an #integrity=<SRI> fragment (json-ld-bp #82) or an ?integrity=<SRI>
// query parameter (#96). jsonld.js passes the full URL, carrier
// intact, to the loader, and createSecureDocumentLoader keys its
// integrity map by that exact URL, so the package loader verifies
// carrier pins natively. The stub only has to serve fixture bytes:
// by full request URL when the case provides a servedContexts map,
// else by the URL with the carrier stripped.
function stripCarrier(url) {
  let out = url;
  const hashIdx = out.indexOf('#');
  if (hashIdx >= 0 && out.slice(hashIdx + 1).startsWith('integrity=')) {
    out = out.slice(0, hashIdx);
  }
  const qIdx = out.indexOf('?');
  if (qIdx >= 0) {
    const head = out.slice(0, qIdx);
    const kept = out.slice(qIdx + 1).split('&')
      .filter((part) => !part.startsWith('integrity='));
    out = kept.length ? `${head}?${kept.join('&')}` : head;
  }
  return out;
}

async function runExpansion(entry) {
  const opts = entry.options ?? {};
  const doc = readFixtureJson(entry.input);
  const served = opts.servedContext ? readFixture(opts.servedContext) : null;
  const servedMap = opts.servedContexts
    ? new Map(Object.entries(opts.servedContexts)
        .map(([u, rel]) => [u, readFixture(rel)]))
    : null;
  let fetches = 0;
  const stubBaseLoader = async (url) => {
    fetches += 1;
    let bytes;
    if (servedMap && servedMap.has(url)) {
      bytes = servedMap.get(url);
    } else if (served !== null && stripCarrier(url) === opts.contextUrl) {
      bytes = served;
    } else {
      throw new Error(`stub loader: no fixture for ${url}`);
    }
    return {
      contentType: 'application/ld+json',
      contextUrl: null,
      documentUrl: url,
      document: bytes,
    };
  };
  const integrityMap = opts.integrity ? new Map(Object.entries(opts.integrity)) : undefined;
  const loader = createSecureDocumentLoader(stubBaseLoader, toJsAllowlist(opts.allowlist), integrityMap);

  let expanded;
  try {
    expanded = await jsonld.expand(doc, { documentLoader: loader });
  } catch (err) {
    if (entry.expectError) {
      const chain = errorChainText(err);
      if (!chain.includes(entry.expectError)) {
        return fail(`error chain did not contain "${entry.expectError}": ${chain.slice(0, 300)}`);
      }
      if (entry.expectFetches !== undefined && fetches !== entry.expectFetches) {
        return fail(`expected ${entry.expectFetches} stub fetches, saw ${fetches}`);
      }
      return pass();
    }
    return fail(`unexpected error: ${errorChainText(err).slice(0, 300)}`);
  }
  if (entry.expectError) {
    return fail(`expected rejection with "${entry.expectError}" but expansion succeeded`);
  }
  if (entry.expect) {
    const expected = readFixtureJson(entry.expect);
    if (!deepEqual(expanded, expected)) {
      return fail(`expansion mismatch: got ${JSON.stringify(expanded)} expected ${JSON.stringify(expected)}`);
    }
  }
  if (entry.expectFetches !== undefined && fetches !== entry.expectFetches) {
    return fail(`expected ${entry.expectFetches} stub fetches, saw ${fetches}`);
  }
  return pass();
}

function runObjectVerification(entry) {
  const obj = readFixtureJson(entry.input);
  const declared = entry.options.declared;
  let result;
  try {
    result = verifyIntegrity(obj, declared);
  } catch (err) {
    if (entry.expectError && String(err.message).includes(entry.expectError)) return pass();
    return fail(`unexpected error: ${err.message}`);
  }
  if (entry.expectResult !== undefined) {
    return result === entry.expectResult
      ? pass()
      : fail(`verifyIntegrity returned ${result}, expected ${entry.expectResult}`);
  }
  return fail('object verification case has no expectResult');
}

const pass = () => ({ status: 'pass', detail: '' });
const fail = (detail) => ({ status: 'fail', detail });

for (const entry of manifest.sequence) {
  let outcome;
  try {
    outcome = entry.testClass === 'test:ObjectVerificationTest'
      ? runObjectVerification(entry)
      : await runExpansion(entry);
  } catch (err) {
    outcome = fail(`driver error: ${err.message}`);
  }
  console.log(JSON.stringify({ id: entry['@id'], name: entry.name, ...outcome }));
}
