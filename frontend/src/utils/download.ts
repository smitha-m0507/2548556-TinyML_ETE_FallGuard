function csvCell(value: unknown): string {
  if (value === null || value === undefined) return ''
  const text = String(value)
  const safeText = /^[=+\-@\t\r]/.test(text) ? `'${text}` : text
  return /[",\r\n]/.test(safeText)
    ? `"${safeText.replace(/"/g, '""')}"`
    : safeText
}

export function toCsv(headers: string[], rows: unknown[][]): string {
  return [headers, ...rows]
    .map(row => row.map(csvCell).join(','))
    .join('\r\n')
}

function downloadText(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.hidden = true
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 0)
}

export function downloadJson(filename: string, value: unknown): void {
  downloadText(filename, JSON.stringify(value, null, 2), 'application/json;charset=utf-8')
}

export function downloadCsv(filename: string, headers: string[], rows: unknown[][]): void {
  downloadText(filename, `\uFEFF${toCsv(headers, rows)}`, 'text/csv;charset=utf-8')
}
