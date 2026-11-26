/**
 * Security Extensions for JSON-LD
 *
 * Provides:
 * - @integrity: SHA-256/384/512 hash verification for contexts
 * - Context allowlists: Restrict which remote contexts can be loaded
 * - Resource limits: Prevent DoS via recursion/exhaustion
 */

import * as crypto from 'crypto';
import { KEYWORD_INTEGRITY } from '../keywords.js';
import { IntegrityContext, ResourceLimits, ContextAllowlist } from '../types.js';

// ── Default Resource Limits ───────────────────────────────────────

export const DEFAULT_RESOURCE_LIMITS: Required<ResourceLimits> = {
  maxContextDepth: 10,
  maxGraphDepth: 100,
  maxDocumentSize: 10 * 1024 * 1024, // 10 MB
  maxExpansionTime: 30_000, // 30 seconds
};

// ── Context Integrity ─────────────────────────────────────────────

type HashAlgorithm = 'sha256' | 'sha384' | 'sha512';

const SUPPORTED_ALGORITHMS: readonly string[] = ['sha256', 'sha384', 'sha512'];

/**
 * Serializes a value byte-identically to the Python reference
 * implementation's `json.dumps(value, sort_keys=True)` with all other
 * json.dumps defaults in effect:
 *
 * - object keys sorted lexicographically (recursively);
 * - item separator ", " and key separator ": " (spaces included);
 * - strings escaped as ASCII (ensure_ascii=True): any code unit outside
 *   0x20-0x7E is emitted as a \uXXXX escape with lowercase hex, in
 *   addition to the standard \" \\ \b \f \n \r \t escapes;
 * - numbers formatted as Python's json encoder formats them
 *   (see formatPythonNumber).
 *
 * This is the serialization spec/security.md section 3.3 calls
 * "canonical key ordering"; matching the Python byte stream exactly is
 * what makes Python- and JS-computed @integrity hashes interchangeable.
 */
function canonicalSerialize(value: unknown, seen: Set<object> = new Set()): string {
  if (value === null) return 'null';

  switch (typeof value) {
    case 'boolean':
      return value ? 'true' : 'false';
    case 'number':
      return formatPythonNumber(value);
    case 'string':
      return escapePythonString(value);
    case 'object': {
      if (seen.has(value)) {
        throw new TypeError('Context is not JSON-serializable: circular reference');
      }
      seen.add(value);
      try {
        if (Array.isArray(value)) {
          const items = value.map((item) =>
            item === undefined || typeof item === 'function' || typeof item === 'symbol'
              ? 'null'
              : canonicalSerialize(item, seen)
          );
          return `[${items.join(', ')}]`;
        }
        const parts: string[] = [];
        for (const key of Object.keys(value).sort()) {
          const v = (value as Record<string, unknown>)[key];
          if (v === undefined || typeof v === 'function' || typeof v === 'symbol') {
            continue; // JSON.stringify semantics: such properties are omitted
          }
          parts.push(`${escapePythonString(key)}: ${canonicalSerialize(v, seen)}`);
        }
        return `{${parts.join(', ')}}`;
      } finally {
        seen.delete(value);
      }
    }
    default:
      throw new TypeError(`Context is not JSON-serializable: unsupported type ${typeof value}`);
  }
}

/** Escapes a string exactly as Python's json encoder with ensure_ascii=True. */
function escapePythonString(s: string): string {
  let out = '"';
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    switch (c) {
      case 0x22: out += '\\"'; break;
      case 0x5c: out += '\\\\'; break;
      case 0x08: out += '\\b'; break;
      case 0x09: out += '\\t'; break;
      case 0x0a: out += '\\n'; break;
      case 0x0c: out += '\\f'; break;
      case 0x0d: out += '\\r'; break;
      default:
        if (c < 0x20 || c > 0x7e) {
          out += '\\u' + c.toString(16).padStart(4, '0');
        } else {
          out += s[i];
        }
    }
  }
  return out + '"';
}

/**
 * Formats a number as Python's json encoder does. Integers print as
 * plain digits. Non-integers use CPython's shortest round-trip float
 * repr rules (scientific notation when the decimal point position is
 * <= -4 or > 16, exponent always signed and padded to two digits,
 * trailing ".0" for integer-valued floats in fixed range).
 *
 * Known limitation: a JS number cannot distinguish an integer-valued
 * float (Python json.loads("1.0") -> 1.0 -> dumps "1.0") from an int
 * (dumps "1"), so integer-valued numbers always print as ints here.
 */
function formatPythonNumber(n: number): string {
  if (Number.isNaN(n)) return 'NaN';
  if (n === Infinity) return 'Infinity';
  if (n === -Infinity) return '-Infinity';

  if (n === 0) return '0';
  const sign = n < 0 ? '-' : '';
  const abs = Math.abs(n);

  // Shortest round-trip digits and decimal point position:
  // value = 0.digits * 10^decpt, digits has no leading/trailing zeros.
  const expForm = abs.toExponential(); // e.g. "1.2345e+3", "1e-5"
  const m = /^(\d)(?:\.(\d+))?e([+-]\d+)$/.exec(expForm)!;
  const digits = (m[1] + (m[2] ?? '')).replace(/0+$/, '') || '0';
  const decpt = parseInt(m[3], 10) + 1;

  if (Number.isInteger(n)) {
    // Python int formatting: plain digits, never scientific.
    if (decpt <= 0) return sign + '0';
    if (decpt >= digits.length) return sign + digits + '0'.repeat(decpt - digits.length);
    return sign + digits.slice(0, decpt) + digits.slice(decpt);
  }

  if (decpt <= -4 || decpt > 16) {
    const mantissa = digits.length > 1 ? `${digits[0]}.${digits.slice(1)}` : digits;
    const exp = decpt - 1;
    const expStr = (exp < 0 ? '-' : '+') + Math.abs(exp).toString().padStart(2, '0');
    return `${sign}${mantissa}e${expStr}`;
  }
  if (decpt <= 0) {
    return `${sign}0.${'0'.repeat(-decpt)}${digits}`;
  }
  if (decpt >= digits.length) {
    return `${sign}${digits}${'0'.repeat(decpt - digits.length)}.0`;
  }
  return `${sign}${digits.slice(0, decpt)}.${digits.slice(decpt)}`;
}

/**
 * Computes an integrity hash for a context string/object.
 *
 * Byte-compatible with the Python reference implementation
 * (`jsonld_ex.security.compute_integrity`): string contexts are hashed
 * as-is; anything else is first serialized with canonicalSerialize
 * (Python `json.dumps(..., sort_keys=True)` semantics).
 *
 * @param context - The context content (string or object to be serialized)
 * @param algorithm - Hash algorithm (default: sha256)
 * @returns Integrity string in format "algorithm-base64hash"
 */
export function computeIntegrity(
  context: string | object,
  algorithm: HashAlgorithm = 'sha256'
): string {
  if (context === null || context === undefined) {
    throw new TypeError('Context must not be None');
  }
  if (!SUPPORTED_ALGORITHMS.includes(algorithm)) {
    throw new Error(`Unsupported algorithm: ${algorithm}`);
  }
  const content = typeof context === 'string'
    ? context
    : canonicalSerialize(context);

  const hash = crypto.createHash(algorithm).update(content, 'utf8').digest('base64');
  return `${algorithm}-${hash}`;
}

/**
 * Verifies a context's content against its declared integrity hash.
 *
 * Mirrors the Python reference implementation: the declared string is
 * split on its first "-"; a missing separator or an unsupported
 * algorithm raises an "Invalid integrity string" error.
 *
 * @param context - The context content
 * @param declaredIntegrity - The expected integrity string
 * @returns true if the hash matches
 */
export function verifyIntegrity(
  context: string | object,
  declaredIntegrity: string
): boolean {
  const sep = declaredIntegrity.indexOf('-');
  const algorithm = sep < 0 ? declaredIntegrity : declaredIntegrity.slice(0, sep);

  if (sep < 0 || !SUPPORTED_ALGORITHMS.includes(algorithm)) {
    throw new Error(`Invalid integrity string: ${declaredIntegrity}`);
  }

  const computed = computeIntegrity(context, algorithm as HashAlgorithm);
  return computed === declaredIntegrity;
}

/**
 * Creates a context reference with integrity verification.
 */
export function integrityContext(
  contextUrl: string,
  contextContent: string | object,
  algorithm: HashAlgorithm = 'sha256'
): IntegrityContext {
  return {
    '@id': contextUrl,
    '@integrity': computeIntegrity(contextContent, algorithm),
  };
}

// ── Context Allowlist ─────────────────────────────────────────────

/**
 * Checks whether a context URL is permitted by the allowlist configuration.
 */
export function isContextAllowed(
  contextUrl: string,
  config: ContextAllowlist
): boolean {
  if (config.blockRemoteContexts) {
    return false;
  }

  // Check exact matches
  if (config.allowed?.includes(contextUrl)) {
    return true;
  }

  // Check patterns
  if (config.patterns) {
    for (const pattern of config.patterns) {
      if (typeof pattern === 'string') {
        // Simple glob: convert * to regex
        const regex = new RegExp(
          '^' + pattern.replace(/\*/g, '.*').replace(/\?/g, '.') + '$'
        );
        if (regex.test(contextUrl)) return true;
      } else if (pattern instanceof RegExp) {
        if (pattern.test(contextUrl)) return true;
      }
    }
  }

  // If allowlist is configured but URL didn't match, deny
  if ((config.allowed && config.allowed.length > 0) ||
    (config.patterns && config.patterns.length > 0)) {
    return false;
  }

  // No allowlist configured = allow all
  return true;
}

/**
 * Creates a secure document loader that enforces allowlists and integrity.
 *
 * Wraps an existing jsonld.js document loader with security checks.
 *
 * @param baseLoader - The underlying document loader (from jsonld.js)
 * @param config - Allowlist configuration
 * @param integrityMap - Optional map of context URL → expected integrity hash
 */
export function createSecureDocumentLoader(
  baseLoader: (url: string) => Promise<any>,
  config: ContextAllowlist,
  integrityMap?: Map<string, string>
): (url: string) => Promise<any> {
  return async (url: string) => {
    // Enforce allowlist
    if (!isContextAllowed(url, config)) {
      throw new Error(
        `Context URL blocked by allowlist: ${url}. ` +
        `Allowed: ${JSON.stringify(config.allowed ?? [])}`
      );
    }

    // Load the document
    const result = await baseLoader(url);

    // Verify integrity if declared. The document is passed through
    // unchanged: strings are hashed as-is and objects go through the
    // canonical serialization in computeIntegrity, matching the Python
    // reference implementation.
    if (integrityMap?.has(url)) {
      const expected = integrityMap.get(url)!;

      if (!verifyIntegrity(result.document, expected)) {
        throw new Error(
          `Context integrity verification failed for ${url}. ` +
          `Expected: ${expected}`
        );
      }
    }

    return result;
  };
}

// ── Resource Limits ───────────────────────────────────────────────

/**
 * Validates a document against resource limits before processing.
 *
 * @throws Error if any limit is exceeded
 */
export function enforceResourceLimits(
  document: string | object,
  limits: ResourceLimits = DEFAULT_RESOURCE_LIMITS
): void {
  const resolved = { ...DEFAULT_RESOURCE_LIMITS, ...limits };

  // Check document size
  const content = typeof document === 'string'
    ? document
    : JSON.stringify(document);

  if (content.length > resolved.maxDocumentSize) {
    throw new Error(
      `Document size ${content.length} bytes exceeds limit of ${resolved.maxDocumentSize} bytes`
    );
  }

  // Check graph depth
  const parsed = typeof document === 'string' ? JSON.parse(document) : document;
  const depth = measureDepth(parsed);

  if (depth > resolved.maxGraphDepth) {
    throw new Error(
      `Document nesting depth ${depth} exceeds limit of ${resolved.maxGraphDepth}`
    );
  }
}

/**
 * Creates a processing timeout wrapper.
 */
export function withTimeout<T>(
  promise: Promise<T>,
  timeoutMs: number,
  operation: string = 'processing'
): Promise<T> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`${operation} timed out after ${timeoutMs}ms`));
    }, timeoutMs);

    promise
      .then((result) => {
        clearTimeout(timer);
        resolve(result);
      })
      .catch((err) => {
        clearTimeout(timer);
        reject(err);
      });
  });
}

// ── Helpers ───────────────────────────────────────────────────────

function measureDepth(obj: any, current: number = 0): number {
  if (obj == null || typeof obj !== 'object') return current;

  let maxDepth = current;

  if (Array.isArray(obj)) {
    for (const item of obj) {
      maxDepth = Math.max(maxDepth, measureDepth(item, current + 1));
    }
  } else {
    for (const value of Object.values(obj)) {
      maxDepth = Math.max(maxDepth, measureDepth(value, current + 1));
    }
  }

  return maxDepth;
}
