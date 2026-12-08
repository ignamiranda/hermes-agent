// Fork (ticket #19): RFC 8252 native sign-in for the Capacitor shell.
//
// Flow (the backend half shipped in #16, contract in
// hermes_cli/dashboard_auth/routes.py):
//   1. The app mints a PKCE pair + state and opens
//      ``{origin}/auth/native/authorize`` in a Chrome Custom Tab
//      (@capacitor/browser) with redirect_uri = APP_REDIRECT_URI.
//   2. The instance redirects to APP_REDIRECT_URI?code=…&state=…, which the
//      OS delivers back into the app (@capacitor/app appUrlOpen).
//   3. The app exchanges code + verifier at ``/auth/native/token`` and
//      thereafter renews at ``/auth/native/refresh``.
// The access token lives in memory only (backend-config); the refresh
// token lives in keystore-backed secure storage. The user's password
// never passes through the app — it is typed into the instance's own
// login page inside the Custom Tab.

import { SecureStorage } from "@aparajita/capacitor-secure-storage";
import { App } from "@capacitor/app";
import { Browser } from "@capacitor/browser";

import {
  normalizeBackendOrigin,
  setBackendAccessToken,
  setConfiguredBackendOrigin,
  configuredBackendOrigin,
} from "./backend-config";

export const APP_REDIRECT_URI = "com.ignaciomiranda.hermes://auth/callback";

const REFRESH_TOKEN_KEY = "hermes.refreshToken";
const PROVIDER_KEY = "hermes.authProvider";
const HTTP_WARNED_PREFIX = "hermes.httpWarned.";

export interface BearerPayload {
  access_token: string;
  refresh_token: string;
  provider: string;
  user_id: string;
}

function base64Url(bytes: Uint8Array): string {
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function randomToken(byteLength: number): string {
  const bytes = new Uint8Array(byteLength);
  crypto.getRandomValues(bytes);
  return base64Url(bytes);
}

/** S256 PKCE challenge for ``verifier`` (RFC 7636 §4.2). */
export async function pkceChallenge(verifier: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
  return base64Url(new Uint8Array(digest));
}

/** True for loopback, RFC 1918, tailnet CGNAT (100.64/10), ``*.ts.net`` and ``*.local`` hosts. */
export function isPrivateOrTailnetHost(hostname: string): boolean {
  const host = hostname.toLowerCase();
  if (host === "localhost" || host.endsWith(".ts.net") || host.endsWith(".local")) return true;
  if (host === "::1" || host.startsWith("fe80:")) return true;
  const v4 = host.match(/^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/);
  if (!v4) return false;
  const [a, b] = [Number(v4[1]), Number(v4[2])];
  if (a === 10 || a === 127) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 192 && b === 168) return true;
  if (a === 100 && b >= 64 && b <= 127) return true;
  return false;
}

export type HttpPolicy = "ok" | "warn" | "refuse";

/** HTTPS is fine anywhere; HTTP only on private/tailnet hosts, after a warning. */
export function httpPolicy(origin: string): HttpPolicy {
  const url = new URL(origin);
  if (url.protocol === "https:") return "ok";
  return isPrivateOrTailnetHost(url.hostname) ? "warn" : "refuse";
}

export function httpWarningAcknowledged(origin: string): boolean {
  try {
    return window.localStorage.getItem(HTTP_WARNED_PREFIX + origin) === "1";
  } catch {
    return false;
  }
}

export function acknowledgeHttpWarning(origin: string): void {
  try {
    window.localStorage.setItem(HTTP_WARNED_PREFIX + origin, "1");
  } catch {
    /* privacy mode — the warning simply shows again next time */
  }
}

export type InstanceCheck =
  | { kind: "capable" }
  | { kind: "incapable" }
  | { kind: "unreachable"; detail: string };

/**
 * Probe an Instance before sign-in. The native authorize route answers a
 * parameterless GET with a 400 validation error on instances that support
 * native sign-in (validation runs before any state is allocated) and 404
 * on instances that predate it.
 */
export async function checkInstance(origin: string): Promise<InstanceCheck> {
  let status: Response;
  try {
    status = await fetch(`${origin}/api/status`);
  } catch {
    return { kind: "unreachable", detail: "No answer from that address." };
  }
  if (!status.ok) {
    return { kind: "unreachable", detail: `Instance answered ${status.status} on /api/status.` };
  }
  let probe: Response;
  try {
    probe = await fetch(`${origin}/auth/native/authorize`, { redirect: "manual" });
  } catch {
    return { kind: "unreachable", detail: "Sign-in probe failed." };
  }
  if (probe.status === 400) return { kind: "capable" };
  if (probe.status === 404) return { kind: "incapable" };
  return { kind: "unreachable", detail: `Unexpected sign-in probe answer: ${probe.status}.` };
}

async function postTokenEndpoint(origin: string, path: string, body: unknown): Promise<BearerPayload> {
  const res = await fetch(`${origin}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`${path} answered ${res.status}`);
  }
  return (await res.json()) as BearerPayload;
}

async function storeSession(origin: string, payload: BearerPayload): Promise<void> {
  await SecureStorage.setItem(REFRESH_TOKEN_KEY, payload.refresh_token);
  try {
    window.localStorage.setItem(PROVIDER_KEY, payload.provider);
  } catch {
    /* provider is only a refresh hint */
  }
  setConfiguredBackendOrigin(origin);
  setBackendAccessToken(payload.access_token);
}

/**
 * Run the full Custom Tab sign-in against ``origin``. Resolves once the
 * session is stored; rejects with a plain-language message on cancel,
 * state mismatch, or any failed step.
 */
export async function signIn(rawOrigin: string): Promise<BearerPayload> {
  const origin = normalizeBackendOrigin(rawOrigin);
  const verifier = randomToken(32);
  const challenge = await pkceChallenge(verifier);
  const state = randomToken(16);
  const authorizeUrl =
    `${origin}/auth/native/authorize?code_challenge=${encodeURIComponent(challenge)}` +
    `&code_challenge_method=S256&redirect_uri=${encodeURIComponent(APP_REDIRECT_URI)}` +
    `&state=${encodeURIComponent(state)}`;

  const code = await new Promise<string>((resolve, reject) => {
    let settled = false;
    let urlHandle: { remove: () => Promise<void> } | undefined;
    let finishedHandle: { remove: () => Promise<void> } | undefined;
    const settle = (fn: () => void) => {
      if (settled) return;
      settled = true;
      void urlHandle?.remove();
      void finishedHandle?.remove();
      fn();
    };
    const timeout = setTimeout(
      () => settle(() => reject(new Error("Sign-in timed out. Try again."))),
      5 * 60 * 1000,
    );
    void App.addListener("appUrlOpen", (data) => {
      if (!data.url.startsWith(APP_REDIRECT_URI)) return;
      const params = new URL(data.url).searchParams;
      settle(() => {
        clearTimeout(timeout);
        if (params.get("state") !== state) {
          reject(new Error("Sign-in answer didn't match the request (state mismatch)."));
        } else if (params.get("error")) {
          reject(new Error(`Sign-in failed: ${params.get("error")}`));
        } else if (params.get("code")) {
          resolve(params.get("code") as string);
        } else {
          reject(new Error("Sign-in answer carried no code."));
        }
      });
    }).then((handle) => {
      urlHandle = handle;
    });
    void Browser.addListener("browserFinished", () => {
      settle(() => {
        clearTimeout(timeout);
        reject(new Error("Sign-in was cancelled."));
      });
    }).then((handle) => {
      finishedHandle = handle;
    });
    void Browser.open({ url: authorizeUrl }).catch((cause) => {
      settle(() => {
        clearTimeout(timeout);
        reject(cause instanceof Error ? cause : new Error("Could not open the sign-in tab."));
      });
    });
  });

  try {
    const payload = await postTokenEndpoint(origin, "/auth/native/token", {
      code,
      code_verifier: verifier,
    });
    await storeSession(origin, payload);
    return payload;
  } finally {
    await Browser.close().catch(() => undefined);
  }
}

/**
 * Restore the previous session at launch: exchange the stored refresh
 * token for a fresh access token. Returns false when there is nothing to
 * restore or the instance rejected the refresh (signed-out state); the
 * stored token is dropped only on an explicit 401.
 */
export async function restoreSession(): Promise<boolean> {
  const origin = configuredBackendOrigin();
  if (!origin) return false;
  const refreshToken = await SecureStorage.getItem(REFRESH_TOKEN_KEY);
  if (!refreshToken) return false;
  let provider = "";
  try {
    provider = window.localStorage.getItem(PROVIDER_KEY) ?? "";
  } catch {
    provider = "";
  }
  let res: Response;
  try {
    res = await fetch(`${origin}/auth/native/refresh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: refreshToken, provider }),
    });
  } catch {
    return false; // Instance unreachable right now; keep the token for a retry.
  }
  if (res.status === 401) {
    await SecureStorage.removeItem(REFRESH_TOKEN_KEY);
    return false;
  }
  if (!res.ok) return false;
  const payload = (await res.json()) as BearerPayload;
  await storeSession(origin, payload);
  return true;
}

/** Local-only sign-out: drop both tokens; the Instance session is untouched. */
export async function signOut(): Promise<void> {
  await SecureStorage.removeItem(REFRESH_TOKEN_KEY);
  setBackendAccessToken(null);
}
