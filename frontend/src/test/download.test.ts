import { describe, expect, it } from 'vitest'
import { toCsv } from '../utils/download'

describe('CSV export formatting', () => {
  it('quotes commas, quotes, and line breaks and protects formula-like text', () => {
    expect(toCsv(['name', 'value'], [['walking, clip.mp4', 'say "hi"\nnext'], ['=1+1', 0.5]]))
      .toBe('name,value\r\n"walking, clip.mp4","say ""hi""\nnext"\r\n\'=1+1,0.5')
  })
})
