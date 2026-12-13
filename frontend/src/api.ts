import type { AskResponse, Citation, Conversation, ConversationSummary, DocumentRecord, UploadResult } from './types'

const baseUrl = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

export class ApiError extends Error {
  status: number
  results?: UploadResult[]
  constructor(message: string, status = 0, results?: UploadResult[]) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.results = results
  }
}

function readableError(body: unknown, status: number): string {
  if (typeof body === 'string' && body.trim()) return body.trim()
  if (Array.isArray(body)) {
    const messages = body.map((item) => {
      if (!item || typeof item !== 'object') return ''
      const result = item as Partial<UploadResult>
      return `${result.filename ? `${result.filename}: ` : ''}${result.error || result.status || ''}`
    }).filter(Boolean)
    if (messages.length) return messages.join(' · ')
  }
  if (body && typeof body === 'object' && 'detail' in body) {
    const detail = (body as { detail?: unknown }).detail
    if (typeof detail === 'string' && detail.trim()) return detail.trim()
    if (Array.isArray(detail)) {
      const messages = detail.map((item) => {
        if (typeof item === 'string') return item
        if (!item || typeof item !== 'object') return ''
        const validation = item as { msg?: unknown; loc?: unknown }
        const location = Array.isArray(validation.loc) ? validation.loc.slice(1).join(' → ') : ''
        const message = typeof validation.msg === 'string' ? validation.msg : ''
        return [location, message].filter(Boolean).join(': ')
      }).filter(Boolean)
      if (messages.length) return messages.join(' · ')
    }
  }
  return `The backend returned an error (${status}).`
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${baseUrl}${path}`, init)
  } catch {
    throw new ApiError('Could not reach the backend. Check that the API is running and the frontend API URL is correct.')
  }
  if (!response.ok) {
    const rawBody = await response.text().catch(() => '')
    let body: unknown = rawBody
    try { body = JSON.parse(rawBody) } catch { /* Keep plain-text HTTP errors readable. */ }
    throw new ApiError(readableError(body, response.status), response.status)
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

async function askStream(
  question: string,
  conversationId: string | null,
  documentIds: string[],
  onSources: (citations: Citation[]) => void,
  onToken: (content: string) => void,
): Promise<AskResponse> {
  let response: Response
  try {
    response = await fetch(`${baseUrl}/chat/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify({
        question,
        stream: true,
        ...(conversationId ? { conversation_id: conversationId } : {}),
        ...(documentIds.length ? { document_ids: documentIds } : {}),
      }),
    })
  } catch {
    throw new ApiError('Could not reach the backend. Check that the API is running and the frontend API URL is correct.')
  }
  if (!response.ok) {
    const rawBody = await response.text().catch(() => '')
    let body: unknown = rawBody
    try { body = JSON.parse(rawBody) } catch { /* Preserve plain-text HTTP errors. */ }
    throw new ApiError(readableError(body, response.status), response.status)
  }
  if (!response.body) throw new ApiError('The backend did not provide a streaming response.', response.status)

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  const completion: { response?: AskResponse } = {}
  let citations: Citation[] = []
  const consumeEvent = (raw: string) => {
    const data = raw.split(/\r?\n/).filter((line) => line.startsWith('data:')).map((line) => line.slice(5).trimStart()).join('\n')
    if (!data) return
    let event: { type?: string; content?: string; detail?: string; citations?: Citation[]; answer?: string; conversation_id?: string }
    try { event = JSON.parse(data) as typeof event } catch { throw new ApiError('The backend sent an unreadable streaming event.', response.status) }
    if (event.type === 'sources') {
      citations = event.citations ?? []
      onSources(citations)
    }
    else if (event.type === 'token' && typeof event.content === 'string') onToken(event.content)
    else if (event.type === 'error') throw new ApiError(event.detail || 'Could not complete the answer.', 502)
    else if (event.type === 'complete' && typeof event.answer === 'string' && typeof event.conversation_id === 'string') {
      completion.response = { answer: event.answer, citations: [], conversation_id: event.conversation_id }
    }
  }

  try {
    while (true) {
      const { value, done } = await reader.read()
      buffer += decoder.decode(value, { stream: !done })
      const events = buffer.split(/\r?\n\r?\n/)
      buffer = events.pop() ?? ''
      for (const raw of events) consumeEvent(raw)
      if (completion.response) {
        await reader.cancel().catch(() => undefined)
        break
      }
      if (done) {
        if (buffer.trim()) consumeEvent(buffer)
        break
      }
    }
  } catch (error) {
    await reader.cancel().catch(() => undefined)
    reader.releaseLock()
    if (error instanceof ApiError) throw error
    throw new ApiError('The answer stream was interrupted. Retry the question to check whether it was saved.')
  }
  const completed = completion.response
  reader.releaseLock()
  if (!completed) throw new ApiError('The answer stream ended before completion. Retry the question to check whether it was saved.')
  return { ...completed, citations }
}

export const api = {
  documents: () => request<DocumentRecord[]>('/documents'),
  conversations: () => request<ConversationSummary[]>('/chat/conversations'),
  conversation: (id: string) => request<Conversation>(`/chat/conversations/${encodeURIComponent(id)}`),
  deleteConversation: (id: string) => request<void>(`/chat/conversations/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  deleteDocument: (id: string) => request<void>(`/documents/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  ask: (question: string, conversationId: string | null, documentIds: string[]) => request<AskResponse>('/chat/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, ...(conversationId ? { conversation_id: conversationId } : {}), ...(documentIds.length ? { document_ids: documentIds } : {}) }),
  }),
  askStream,
  upload: (files: File[], onProgress: (progress: number) => void) => new Promise<UploadResult[]>((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${baseUrl}/documents`)
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(Math.round((event.loaded / event.total) * 100))
    }
    xhr.onerror = () => reject(new ApiError('Upload failed because the backend could not be reached.'))
    xhr.ontimeout = () => reject(new ApiError('The upload timed out. Check your connection and try again.'))
    xhr.onload = () => {
      let body: unknown
      try { body = JSON.parse(xhr.responseText) } catch { body = null }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as UploadResult[])
      else reject(new ApiError(readableError(body, xhr.status), xhr.status, Array.isArray(body) ? body as UploadResult[] : undefined))
    }
    const form = new FormData()
    files.forEach((file) => form.append('files', file))
    xhr.send(form)
  }),
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : 'Something went wrong. Please try again.'
}
