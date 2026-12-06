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