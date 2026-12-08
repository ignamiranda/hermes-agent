// Fork (webapp shell, ticket #19 correction): the Capacitor app's front
// door for the WEBAPP. In a browser or Electron this renders the app
// untouched (the bridge auto-installed at import). In the native shell it
// first restores the previous session (refresh token in secure storage);
// failing that it shows the one-screen onboarding — Instance address,
// capability check, Custom Tab sign-in — then installs the browser bridge
// with the Webapp globals synthesized and renders the app. A reauth event
// from the transport (its login navigation is cancelable by design) drops
// the app back here instead of navigating the WebView to a login page.

import { useCallback, useEffect, useState, type FormEvent, type ReactNode } from 'react'

import {
  configuredBackendOrigin,
  isNativeShell,
  normalizeBackendOrigin
} from '@/lib/backend-config'
import { installBrowserDesktopBridge } from '@/lib/browser-desktop-bridge'
import { installBrowserViewport } from '@/lib/browser-viewport'
import {
  acknowledgeHttpWarning,
  checkInstance,
  httpPolicy,
  httpWarningAcknowledged,
  restoreSession,
  signIn,
  signOut
} from '@/lib/native-auth'
import type { BrowserHostGlobals } from '@/lib/platform'

type Phase = 'restoring' | 'out' | 'in'

const pageStyle = {
  minHeight: '100dvh',
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  padding: '1.5rem',
  background: 'var(--background)'
} as const

const cardStyle = {
  width: '100%',
  maxWidth: '24rem',
  display: 'flex',
  flexDirection: 'column',
  gap: '0.75rem'
} as const

const inputStyle = {
  width: '100%',
  padding: '0.75rem',
  fontSize: '1rem',
  borderRadius: '0.5rem',
  border: '1px solid currentColor',
  background: 'transparent',
  color: 'inherit'
} as const

const buttonStyle = {
  padding: '0.75rem',
  fontSize: '1rem',
  borderRadius: '0.5rem',
  border: '1px solid currentColor',
  background: 'transparent',
  color: 'inherit',
  cursor: 'pointer',
  minHeight: '48px'
} as const

/** Present this build to the renderer as a gated Webapp host, then install the bridge. */
function activateWebappHost(): void {
  const win = window as Window & BrowserHostGlobals
  win.__HERMES_UI_SURFACE__ = 'webapp'
  win.__HERMES_AUTH_REQUIRED__ = true

  if (installBrowserDesktopBridge()) {
    installBrowserViewport()
  }
}

function Onboarding({ onSignedIn }: { onSignedIn: () => void }) {
  const [address, setAddress] = useState(() => configuredBackendOrigin() ?? '')
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [warnOrigin, setWarnOrigin] = useState<string | null>(null)
  const [fallbackOrigin, setFallbackOrigin] = useState<string | null>(null)

  async function connect(origin: string) {
    setError('')
    setFallbackOrigin(null)
    setBusy('Checking the instance…')
    const check = await checkInstance(origin)

    if (check.kind === 'unreachable') {
      setBusy('')
      setError(check.detail)
      return
    }

    if (check.kind === 'incapable') {
      setBusy('')
      setFallbackOrigin(origin)
      return
    }

    setBusy('Opening sign-in…')

    try {
      await signIn(origin)
      onSignedIn()
    } catch (cause) {
      setBusy('')
      setError(cause instanceof Error ? cause.message : 'Sign-in failed.')
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    let origin: string

    try {
      origin = normalizeBackendOrigin(address)
    } catch {
      setError("That doesn't look like an instance address. Try https://your-pc:9120")
      return
    }

    const policy = httpPolicy(origin)

    if (policy === 'refuse') {
      setError('HTTP only works for tailnet or home-network addresses. Use HTTPS for anything public.')
      return
    }

    if (policy === 'warn' && !httpWarningAcknowledged(origin)) {
      setWarnOrigin(origin)
      return
    }

    void connect(origin)
  }

  if (warnOrigin) {
    return (
      <div style={pageStyle}>
        <div style={cardStyle}>
          <h1 style={{ fontSize: '1.25rem' }}>Unencrypted connection</h1>
          <p>
            {warnOrigin} uses plain HTTP. On your tailnet or home network that's the usual setup,
            but anything you send can be read by other devices on that network.
          </p>
          <button
            style={buttonStyle}
            onClick={() => {
              acknowledgeHttpWarning(warnOrigin)
              setWarnOrigin(null)
              void connect(warnOrigin)
            }}
          >
            Continue over HTTP
          </button>
          <button style={buttonStyle} onClick={() => setWarnOrigin(null)}>
            Back
          </button>
        </div>
      </div>
    )
  }

  if (fallbackOrigin) {
    return (
      <div style={pageStyle}>
        <div style={cardStyle}>
          <h1 style={{ fontSize: '1.25rem' }}>Web interface mode</h1>
          <p>
            This instance can't do app sign-in (it predates the native sign-in flow). The app can
            still open its own web interface inside the app — you'll sign in there the regular web
            way.
          </p>
          <button style={buttonStyle} onClick={() => window.location.assign(fallbackOrigin)}>
            Open {fallbackOrigin} in the app
          </button>
          <button style={buttonStyle} onClick={() => setFallbackOrigin(null)}>
            Use a different address
          </button>
        </div>
      </div>
    )
  }

  return (
    <div style={pageStyle}>
      <form style={cardStyle} onSubmit={submit}>
        <h1 style={{ fontSize: '1.25rem' }}>Connect to your Hermes</h1>
        <p>Enter the address of the Hermes instance you want this app to use.</p>
        <input
          style={inputStyle}
          type="url"
          inputMode="url"
          autoCapitalize="none"
          autoCorrect="off"
          placeholder="https://your-pc:9120"
          value={address}
          onChange={event => setAddress(event.target.value)}
        />
        {error ? <p role="alert">{error}</p> : null}
        <button style={buttonStyle} type="submit" disabled={busy !== ''}>
          {busy || 'Connect'}
        </button>
      </form>
    </div>
  )
}

export default function NativeGate({ children }: { children: ReactNode }) {
  const native = isNativeShell()
  const [phase, setPhase] = useState<Phase>(native ? 'restoring' : 'in')

  const enter = useCallback(() => {
    activateWebappHost()
    setPhase('in')
  }, [])

  useEffect(() => {
    if (!native) {
      return
    }

    let cancelled = false

    void restoreSession().then(restored => {
      if (!cancelled && restored) {
        enter()
      } else if (!cancelled) {
        setPhase('out')
      }
    })

    return () => {
      cancelled = true
    }
  }, [native, enter])

  // The transport's login navigation is a cancelable event: in the app it
  // means "session dead", so take it over and return to onboarding.
  useEffect(() => {
    if (!native) {
      return
    }

    const onReauth = (event: Event) => {
      event.preventDefault()
      void signOut().then(() => setPhase('out'))
    }

    window.addEventListener('hermes:browser-reauth-required', onReauth)

    return () => window.removeEventListener('hermes:browser-reauth-required', onReauth)
  }, [native])

  if (!native || phase === 'in') {
    return <>{children}</>
  }

  if (phase === 'restoring') {
    return (
      <div style={pageStyle}>
        <p>Reconnecting to your Hermes…</p>
      </div>
    )
  }

  return <Onboarding onSignedIn={enter} />
}
