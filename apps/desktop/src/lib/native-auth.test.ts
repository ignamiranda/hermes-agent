// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { backendAccessToken, configuredBackendOrigin } from "./backend-config";
import {
  APP_REDIRECT_URI,
  checkInstance,
  httpPolicy,
  isPrivateOrTailnetHost,
  pkceChallenge,
  restoreSession,
  signIn,
} from "./native-auth";

const mocks = vi.hoisted(() => ({
  appHandlers: new Map<string, (data: { url: string }) => void>(),
  secureStore: new Map<string, string>(),
  browserOpen: vi.fn(async (_options: { url: string }) => undefined),
}));

vi.mock("@capacitor/app", () => ({
  App: {
    addListener: vi.fn(async (event: string, handler: (data: { url: string }) => void) => {
      mocks.appHandlers.set(event, handler);
      return { remove: async () => undefined };
    }),
  },
}));

vi.mock("@capacitor/browser", () => ({
  Browser: {
    open: mocks.browserOpen,
    close: vi.fn(async () => undefined),
    addListener: vi.fn(async () => ({ remove: async () => undefined })),
  },
}));

vi.mock("@aparajita/capacitor-secure-storage", () => ({
  SecureStorage: {
    getItem: vi.fn(async (key: string) => mocks.secureStore.get(key) ?? null),
    setItem: vi.fn(async (key: string, value: string) => {
      mocks.secureStore.set(key, value);
    }),
    removeItem: vi.fn(async (key: string) => {
      mocks.secureStore.delete(key);
    }),
  },
}));

const ORIGIN = "https://pc.example:9119";

function stubEnvironment() {
  Object.defineProperty(window, "Capacitor", {
    configurable: true,
    value: { isNativePlatform: () => true },
    writable: true,
  });
  // This repo's jsdom ships no Web Storage; a Map-backed stand-in on
  // window is what backend-config reads.
  const map = new Map<string, string>();
  Object.defineProperty(window, "localStorage", {
    configurable: true,
    value: {
      getItem: (k: string) => map.get(k) ?? null,
      setItem: (k: string, v: string) => void map.set(k, String(v)),
      removeItem: (k: string) => void map.delete(k),
      clear: () => map.clear(),
    },
    writable: true,
  });
}

function jsonResponse(status: number, body: unknown) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const TOKEN_PAYLOAD = {
  access_token: "access-1",
  refresh_token: "refresh-1",
  provider: "nous",
  user_id: "u1",
};

beforeEach(() => {
  stubEnvironment();
  mocks.appHandlers.clear();
  mocks.secureStore.clear();
  mocks.browserOpen.mockClear();
});

afterEach(() => {
  vi.unstubAllGlobals();
  Reflect.deleteProperty(window, "Capacitor");
  Reflect.deleteProperty(window, "localStorage");
});

describe("pkceChallenge", () => {
  it("matches the RFC 7636 appendix B vector", async () => {
    await expect(pkceChallenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk")).resolves.toBe(
      "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
    );
  });
});

describe("http policy (ticket #19)", () => {
  it("classifies hosts", () => {
    expect(isPrivateOrTailnetHost("192.168.1.20")).toBe(true);
    expect(isPrivateOrTailnetHost("100.115.234.101")).toBe(true);
    expect(isPrivateOrTailnetHost("ignacioitx.tail957beb.ts.net")).toBe(true);
    expect(isPrivateOrTailnetHost("localhost")).toBe(true);
    expect(isPrivateOrTailnetHost("203.0.113.9")).toBe(false);
    expect(isPrivateOrTailnetHost("example.com")).toBe(false);
  });

  it("allows https anywhere, warns on private http, refuses public http", () => {
    expect(httpPolicy("https://example.com:9119")).toBe("ok");
    expect(httpPolicy("http://192.168.1.20:9119")).toBe("warn");
    expect(httpPolicy("http://example.com:9119")).toBe("refuse");
  });
});

describe("checkInstance", () => {
  it("capable when the authorize route validates (400)", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        url.endsWith("/api/status") ? jsonResponse(200, {}) : jsonResponse(400, {}),
      ),
    );
    await expect(checkInstance(ORIGIN)).resolves.toEqual({ kind: "capable" });
  });

  it("incapable when the authorize route is absent (404)", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        url.endsWith("/api/status") ? jsonResponse(200, {}) : jsonResponse(404, {}),
      ),
    );
    await expect(checkInstance(ORIGIN)).resolves.toEqual({ kind: "incapable" });
  });

  it("unreachable when nothing answers", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("down");
      }),
    );
    await expect(checkInstance(ORIGIN)).resolves.toMatchObject({ kind: "unreachable" });
  });
});

describe("signIn", () => {
  function stubTokenFetch() {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.endsWith("/auth/native/token")) return jsonResponse(200, TOKEN_PAYLOAD);
        throw new Error(`unexpected fetch ${url}`);
      }),
    );
  }

  async function fireCallback(mutate: (params: URLSearchParams) => void) {
    await vi.waitFor(() => expect(mocks.browserOpen).toHaveBeenCalled());
    const authorizeUrl = new URL(mocks.browserOpen.mock.calls[0][0].url);
    const params = new URLSearchParams({
      code: "gw-code",
      state: authorizeUrl.searchParams.get("state") as string,
    });
    mutate(params);
    const handler = mocks.appHandlers.get("appUrlOpen");
    expect(handler).toBeDefined();
    handler!({ url: `${APP_REDIRECT_URI}?${params.toString()}` });
  }

  it("completes the PKCE round trip and stores the session", async () => {
    stubTokenFetch();
    const pending = signIn(ORIGIN);
    await fireCallback(() => undefined);
    await expect(pending).resolves.toMatchObject({ access_token: "access-1" });

    const authorizeUrl = new URL(mocks.browserOpen.mock.calls[0][0].url);
    expect(authorizeUrl.pathname).toBe("/auth/native/authorize");
    expect(authorizeUrl.searchParams.get("code_challenge_method")).toBe("S256");
    expect(authorizeUrl.searchParams.get("redirect_uri")).toBe(APP_REDIRECT_URI);
    expect(mocks.secureStore.get("hermes.refreshToken")).toBe("refresh-1");
    expect(configuredBackendOrigin()).toBe(ORIGIN);
    expect(backendAccessToken()).toBe("access-1");
  });

  it("rejects a callback whose state does not match", async () => {
    stubTokenFetch();
    const pending = signIn(ORIGIN);
    const assertion = expect(pending).rejects.toThrow(/state mismatch/);
    await fireCallback((params) => params.set("state", "forged"));
    await assertion;
    expect(mocks.secureStore.get("hermes.refreshToken")).toBeUndefined();
  });
});

describe("restoreSession", () => {
  it("renews from the stored refresh token and rotates it", async () => {
    window.localStorage.setItem("hermes.backendOrigin", ORIGIN);
    mocks.secureStore.set("hermes.refreshToken", "refresh-1");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.endsWith("/auth/native/refresh")) {
          return jsonResponse(200, { ...TOKEN_PAYLOAD, refresh_token: "refresh-2" });
        }
        throw new Error(`unexpected fetch ${url}`);
      }),
    );
    await expect(restoreSession()).resolves.toBe(true);
    expect(mocks.secureStore.get("hermes.refreshToken")).toBe("refresh-2");
    expect(backendAccessToken()).toBe("access-1");
  });

  it("drops the stored token on a 401 and reports signed-out", async () => {
    window.localStorage.setItem("hermes.backendOrigin", ORIGIN);
    mocks.secureStore.set("hermes.refreshToken", "refresh-dead");
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse(401, { error: "session_expired" })));
    await expect(restoreSession()).resolves.toBe(false);
    expect(mocks.secureStore.get("hermes.refreshToken")).toBeUndefined();
  });
});
