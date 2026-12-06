import type { CapacitorConfig } from '@capacitor/cli';

// Fork (ticket #17): Capacitor shell config. The web UI is bundled from
// `dist-capacitor` (see the `build:capacitor` script) so the stock dashboard
// build (`hermes_cli/web_dist`) is untouched. CapacitorHttp is enabled per
// the ticket #12 decision; the remote-REST transport that uses it is #18.
const config: CapacitorConfig = {
  appId: 'com.ignaciomiranda.hermes',
  appName: 'Hermes',
  webDir: 'dist-capacitor',
  plugins: {
    CapacitorHttp: {
      enabled: true,
    },
  },
};

export default config;
