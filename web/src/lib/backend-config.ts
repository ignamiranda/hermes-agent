// Fork (ticket #18): the native shell's configured backend — one Instance
// origin plus its bearer access token.
//
// The web build is served BY its backend, so it never configures one: every
// reader below returns null outside the Capacitor shell and the API layer
// keeps upstream's same-origin behaviour exactly. Inside the shell the app
// has no serving backend, so onboarding (#19) stores the Instance the user
// picked here and the API layer re-bases its requests onto that origin,
// bearer-only (see api-request-scope.ts and api.ts).
//
// Storage: the origin (not a secret) persists in localStorage. The access
// token lives in memory only (ticket #19) — it is set by native-auth after
// sign-in or a refresh and dies with the app process. The refresh token
// never passes through here; native-auth keeps it in keystore-backed
// secure storage.

const ORIGIN_KEY = "hermes.backendOrigin";

let memoryAccessToken: string | null = null;

declare global {
  interface Window {
    Capacitor?: { isNativePlatform?: () => boolean };
  }
}

/** True only inside the Capacitor native shell (never in a browser tab). */
export function isNativeShell(): boolean {
  if (typeof window === "undefined") return false;
  try {
    return window.Capacitor?.isNativePlatform?.() === true;
  } catch {
    return false;
  }
}

function storage(): Storage | null {
  try {
    return typeof window === "undefined" ? null : window.localStorage;
  } catch {
    return null;
  }
}

/**
 * Canonical form of a user-entered Instance address: the bare origin
 * (``scheme://host[:port]``) of an http/https URL. Anything else — another
 * scheme, credentials in the URL, an unparseable string — throws, so a
 * stored value can never smuggle a path or a second authority into the
 * API layer's request targets.
 */
export function normalizeBackendOrigin(raw: string): string {
  let parsed: URL;
  try {
    parsed = new URL(raw.trim());
  } catch {
    throw new Error(`Not a valid backend address: ${raw}`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`Backend address must be http(s): ${raw}`);
  }
  if (parsed.username || parsed.password) {
    throw new Error(`Backend address must not contain credentials: ${raw}`);
  }
  return parsed.origin;
}

/** The configured Instance origin, or null on the web / before onboarding. */
export function configuredBackendOrigin(): string | null {
  if (!isNativeShell()) return null;
  const raw = storage()?.getItem(ORIGIN_KEY);
  if (!raw) return null;
  try {
    return normalizeBackendOrigin(raw);
  } catch {
    return null;
  }
}

export function setConfiguredBackendOrigin(raw: string | null): void {
  const store = storage();
  if (!store) return;
  if (raw === null) {
    store.removeItem(ORIGIN_KEY);
  } else {
    store.setItem(ORIGIN_KEY, normalizeBackendOrigin(raw));
  }
}

/** The bearer access token for the configured Instance (native flow). */
export function backendAccessToken(): string | null {
  if (!isNativeShell()) return null;
  return memoryAccessToken;
}

export function setBackendAccessToken(token: string | null): void {
  memoryAccessToken = token;
}

/** True when ``url`` is an absolute URL on the configured Instance origin. */
export function isConfiguredBackendTarget(url: string): boolean {
  const origin = configuredBackendOrigin();
  if (!origin) return false;
  try {
    return new URL(url).origin === origin;
  } catch {
    return false;
  }
}
