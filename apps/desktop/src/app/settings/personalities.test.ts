import { describe, expect, it } from 'vitest'

import type { HermesConfigRecord } from '@/types/hermes'

import {
  draftFromPersonality,
  findCustomPersonality,
  personalityPromptText,
  validatePersonalityDraft,
  withoutPersonality,
  withPersonality
} from './personalities'

describe('withoutPersonality', () => {
  it('removes an entry called like an Object.prototype member, and names its path', () => {
    // The form accepts `constructor`; a dotted-path reader that guards prototype keys threw on its
    // removal and wedged every later save of the page.
    const base = { personalities: { constructor: 'Build things.', bard: 'Sing.' } }
    expect(validatePersonalityDraft({}, { name: 'constructor', description: '', systemPrompt: 'x' })).toEqual({})

    const { config, unset } = withoutPersonality(base, 'constructor')

    expect(config.personalities).toEqual({ bard: 'Sing.' })
    expect(unset).toEqual([['personalities', 'constructor']])
  })
})

describe('personalityPromptText', () => {
  const config = (value: Record<string, unknown>) => value as HermesConfigRecord

  it('returns the built-in prompt verbatim', () => {
    expect(personalityPromptText(config({}), 'concise')).toBe(
      'You are a concise assistant. Keep responses brief and to the point.'
    )
  })

  it('lets a user entry win over the built-in of the same name', () => {
    expect(personalityPromptText(config({ agent: { personalities: { pirate: 'Talk like a librarian.' } } }), 'pirate')).toBe(
      'Talk like a librarian.'
    )
  })

  it('renders a structured entry with its tone and style, as the runtime does', () => {
    const own = config({ personalities: { boss: { system_prompt: 'Be terse.', tone: 'dry', style: 'plain' } } })

    expect(personalityPromptText(own, 'boss')).toBe('Be terse.\nTone: dry\nStyle: plain')
  })

  it('answers empty for a neutral spelling or a name nothing defines', () => {
    expect(personalityPromptText(config({}), '')).toBe('')
    expect(personalityPromptText(config({}), 'default')).toBe('')
    expect(personalityPromptText(config({}), 'no-such-personality')).toBe('')
  })
})

describe('draftFromPersonality', () => {
  // Every shape the config accepts must open in the editor with the prompt the runtime renders.
  const config = {
    personalities: {
      listed: ['Line one.', '  ', 'Line two.'],
      nested: { description: 'Two lines', system_prompt: ['First.', 'Second.'] },
      stern: { tone: 'Stern' }
    }
  }

  it('opens a list-valued prompt as its lines', () => {
    expect(draftFromPersonality(findCustomPersonality(config, 'listed')).systemPrompt).toBe('Line one.\nLine two.')
    expect(draftFromPersonality(findCustomPersonality(config, 'nested'))).toEqual({
      name: 'nested',
      description: 'Two lines',
      systemPrompt: 'First.\nSecond.'
    })
  })

  it('saves a tone-only entry without demanding a prompt it never had', () => {
    const stern = findCustomPersonality(config, 'stern')
    const draft = { ...draftFromPersonality(stern), description: 'Strict' }

    expect(validatePersonalityDraft(config, draft, stern)).toEqual({})
    expect(withPersonality(config, draft, stern).personalities).toMatchObject({
      stern: { description: 'Strict', tone: 'Stern' }
    })
    expect(withPersonality(config, draft, stern).personalities).not.toHaveProperty('stern.system_prompt')
  })
})
