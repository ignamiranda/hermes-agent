import type { CapacitorConfig } from '@capacitor/cli';

// Fork (correction of tickets #17/#19): the Android app wraps the Hermes
// WEBAPP — this package's `dist-webapp` build (build:webapp) — not the
// dashboard in web/. The first shell (web/capacitor.config.ts) bundled the
// wrong frontend; it stays in the tree for reference but is no longer the
// product. CapacitorHttp stays enabled per the ticket #12 decision.
const config: CapacitorConfig = {
  appId: 'com.ignaciomiranda.hermes',
  appName: 'Hermes',
  webDir: 'dist-webapp',
  plugins: {
    CapacitorHttp: {
      enabled: true,
    },
  },
};

export default config;
