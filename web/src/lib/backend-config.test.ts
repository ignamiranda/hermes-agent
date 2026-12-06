// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
  backendAccessToken,
  configuredBackendOrigin,
  isConfiguredBackendTarget,
  isNativeShell,
  normalizeBackendOrigin,
  setBackendAccessToken,
  setConfiguredBackendOrigin,
} from "./backend-config";

function stubNativeShell() {
  Object.defineProperty(window, "Capacitor", {
    configurable: true,
    value: { isNativePlatform: () => true },
    writable: true,
  });
}

// This repo's jsdom ships no Web Storage; install a Map-backed stand-in on
// window, which is exactly what backend-config reads.
function stubStorage() {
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

beforeEach(() => {
  stubStorage();
});

afterEach(() => {
  Reflect.deleteProperty(window, "Capacitor");
  Reflect.deleteProperty(window, "localStorage");
});

describe("normalizeBackendOrigin", () => {
  it("reduces an entered address to its bare origin", () => {
    expect(normalizeBackendOrigin("https://pc.example.ts.net:9119/")).toBe(
      "https://pc.example.ts.net:9119",
    );
    expect(normalizeBackendOrigin("http://192.168.1.20:9119/some/path?x=1")).toBe(
      "http://192.168.1.20:9119",
    );
  });

  it("rejects non-http(s), credentialed, and unparseable addresses", () => {
    expect(() => normalizeBackendOrigin("ftp://pc.example:9119")).toThrow();
    expect(() => normalizeBackendOrigin("https://user:pw@pc.example:9119")).toThrow();
    expect(() => normalizeBackendOrigin("not a url")).toThrow();
  });
});

describe("configured backend (ticket #18)", () => {
  it("is inert in a browser even when storage was seeded", () => {
    window.localStorage.setItem("hermes.backendOrigin", "https://pc.example:9119");
    window.localStorage.setItem("hermes.backendAccessToken", "tok");
    expect(isNativeShell()).toBe(false);
    expect(configuredBackendOrigin()).toBeNull();
    expect(backendAccessToken()).toBeNull();
    expect(isConfiguredBackendTarget("https://pc.example:9119/api/status")).toBe(false);
  });

  it("round-trips origin and token inside the native shell", () => {
    stubNativeShell();
    setConfiguredBackendOrigin("https://pc.example:9119/");
    setBackendAccessToken("tok-123");
    expect(configuredBackendOrigin()).toBe("https://pc.example:9119");
    expect(backendAccessToken()).toBe("tok-123");
    setBackendAccessToken(null);
    expect(backendAccessToken()).toBeNull();
    setConfiguredBackendOrigin(null);
    expect(configuredBackendOrigin()).toBeNull();
  });

  it("matches targets by exact origin only", () => {
    stubNativeShell();
    setConfiguredBackendOrigin("https://pc.example:9119");
    expect(isConfiguredBackendTarget("https://pc.example:9119/api/status")).toBe(true);
    expect(isConfiguredBackendTarget("https://pc.example:9120/api/status")).toBe(false);
    expect(isConfiguredBackendTarget("https://evil.example/api/status")).toBe(false);
    expect(isConfiguredBackendTarget("/api/status")).toBe(false);
  });
});
