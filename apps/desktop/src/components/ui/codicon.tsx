import type { Icon } from '@tabler/icons-react'
import type * as React from 'react'

import type { PixelIconName } from '@/lib/pixel-icon-registry'
import { type CodiconAlias, pixelForCodicon } from '@/lib/pixel-icons'
import { cn } from '@/lib/utils'
import { usePortalPresentation } from '@/store/shell-presentation'

import { PixelIcon } from './pixel-icon'

export interface CodiconProps extends React.HTMLAttributes<HTMLElement> {
  name: string
  /** The portal-shell glyph to draw in place of `name`'s own twin, named either as a pixel
   *  glyph (`sort-vertical`) or as a codicon alias (`catalog-sort`). A role the two shells
   *  draw differently names its own alias here (the `Gateway` precedent): classic keeps
   *  `name`'s font glyph, the redesign draws this one. */
  pixel?: PixelIconName | CodiconAlias
  size?: number | string
  spinning?: boolean
}

/** The portal glyph to draw: the override when given (resolved through the codicon alias
 *  table), else `name`'s own twin. */
function portalGlyph(name: string, pixel?: PixelIconName | CodiconAlias): PixelIconName | null {
  if (!pixel) {
    return pixelForCodicon(name)
  }

  return (pixelForCodicon(pixel) ?? pixel) as PixelIconName
}

/** A codicon font glyph — or, under the portal shell, its Pixelarticons twin. The pixel SVG keeps
 *  the `codicon codicon-<name>` classes and a 1em box, so every rule that sizes, colours or spins a
 *  codicon by font-size and class applies to it unchanged. */
export function Codicon({ className, name, pixel, size, spinning, style, ...props }: CodiconProps) {
  const mapped = portalGlyph(name, pixel)
  const portal = usePortalPresentation()
  const classes = cn('codicon', `codicon-${name}`, spinning && 'codicon-modifier-spin', className)
  const sized = { ...(size != null && size !== '' ? { fontSize: size } : {}), ...style }

  if (portal && mapped) {
    return (
      <PixelIcon
        height="1em"
        width="1em"
        {...(props as React.SVGAttributes<SVGSVGElement>)}
        className={classes}
        name={mapped}
        style={sized}
      />
    )
  }

  return <i aria-hidden="true" className={classes} style={sized} {...props} />
}

/** Wrap a codicon as a Tabler-shaped icon for nav rows that expect `IconComponent`. */
export function codiconIcon(name: string): Icon {
  function CodiconIcon({ className }: { className?: string }) {
    return <Codicon aria-hidden className={cn('leading-none', className)} name={name} size="1em" />
  }

  CodiconIcon.displayName = `Codicon(${name})`

  return CodiconIcon as Icon
}
