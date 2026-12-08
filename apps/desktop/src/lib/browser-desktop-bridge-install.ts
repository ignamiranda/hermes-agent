import { isNativeShell } from './backend-config'
import { installBrowserDesktopBridge } from './browser-desktop-bridge'
import { installBrowserViewport } from './browser-viewport'

// Fork (webapp shell): in the Capacitor app the bridge installs only after
// the NativeGate restores a session or completes sign-in, so the automatic
// install is skipped there; the gate calls the same two functions itself.
if (typeof window !== 'undefined' && !isNativeShell() && installBrowserDesktopBridge()) {
  installBrowserViewport()
}
