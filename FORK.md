# FORK.md â€” what this fork changes, and why

This repo is a fork of NousResearch/hermes-agent. `main` is a pure upstream
mirror and is never committed to; all fork work lives on the `android` branch.
The fork packages the web app as a personal Android app (Capacitor) with a
mobile-first UX centred on the bot chat. Spec: GitHub issue #14 on this repo;
build tickets: #15â€“#27.

## The rule

Every upstream file the fork **modifies** gets a line in the table below:
the file, what changed, and why. Files the fork **adds** need no line.
If a change is not in this table, it is not part of the fork.

## Modified upstream files

| File | What changed | Why |
|---|---|---|
| `.gitignore` | Added `web/dist-capacitor/` | Ticket #17: the Capacitor bundle output is a build artifact, like `hermes_cli/web_dist/` |
| `web/package.json` | Added `@capacitor/core`, `@capacitor/android` (deps) and `@capacitor/cli` (devDep), all pinned to the 8.6 line; added the `build:capacitor` script (`vite build --outDir dist-capacitor`) | Ticket #17: Capacitor shell. 8.6 ≥ 8.5.1, the first line patched for GHSA-rvm3-566m-v7fv; the separate output dir leaves the stock dashboard build untouched |
| `pnpm-lock.yaml` | Lockfile entries for the Capacitor packages above | Mechanical consequence of the `web/package.json` change |
| `hermes_cli/dashboard_auth/routes.py` | Native authorize now also accepts a canonical reverse-domain private-use redirect scheme (RFC 8252 §7.1) via `_validate_native_redirect_uri` / `_validate_private_use_redirect_uri`; loopback validation and messages unchanged | Ticket #16: a phone has no loopback listener in the system browser, so the app receives the sign-in callback on its custom scheme. Written to be offered upstream |
| `hermes_cli/dashboard_auth/native_flow.py` | Comment on the pending-authorization `redirect_uri` field updated to mention private-use schemes | Ticket #16, same change |
| `tests/hermes_cli/test_dashboard_auth_native_flow.py` | Added `test_native_redirect_uri_accepts_private_use_scheme` (accept + reject boundary cases through the full authorize → callback → token round trip) | Ticket #16, same change |
| `web/src/lib/api-request-scope.ts` | `sameOriginRequestUrl` re-bases relative paths onto the configured Instance origin in the native shell and allows absolute URLs only to that exact origin | Ticket #18: the one origin seam for remote REST; web behaviour unchanged when no backend is configured |
| `web/src/lib/api.ts` | `fetchJSON`/`authedFetch`: targets on the configured origin go bearer-only (`Authorization` header, `credentials: "omit"`, CORS mode, no session header); a backend 401 clears the stored token and throws instead of navigating to the Instance's web login | Ticket #18: bearer-only remote auth, no cookie can ride to the remote host, 401 surfaces as signed-out state |
| `web/src/lib/api.test.ts` | Added the "native backend transport" cases (re-basing, bearer-only headers, off-origin refusal with no fetch, backend 401) | Ticket #18, same change |
| `web/src/lib/backend-config.ts` | Access token moved from localStorage to memory-only storage | Ticket #19: access tokens must not persist at rest; the refresh token lives in keystore-backed secure storage (native-auth.ts) |
| `web/src/main.tsx` | `<App />` wrapped in the fork's `NativeGate` (session restore + onboarding in the native shell; a no-op in the browser) | Ticket #19 |
| `web/package.json` / `pnpm-lock.yaml` | Added `@capacitor/app`, `@capacitor/browser` (Custom Tab + deep links) and `@aparajita/capacitor-secure-storage` (keystore-backed refresh token) | Ticket #19 |
| `web/android/app/src/main/AndroidManifest.xml` | Added the `com.ignaciomiranda.hermes://auth` VIEW intent filter on MainActivity (fork-owned platform file) | Ticket #19: delivers the sign-in callback into the app |