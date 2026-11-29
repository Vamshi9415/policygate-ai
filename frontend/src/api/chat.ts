import { ApiError, apiClient, getApiBaseUrl } from './client'
import type {
  ChatProgressEvent,
  ChatRequest,
  ChatResponse,
  ConversationTranscript,
  ConversationSummary,
} from '../types/chat'

const CHAT_REQUEST_TIMEOUT_MS = 120_000

export async function sendChatMessage(payload: ChatRequest): Promise<ChatResponse> {
  const response = await apiClient.post<ChatResponse>('/chat', payload, {
    timeout: CHAT_REQUEST_TIMEOUT_MS,
  })
  return response.data
}

/**
 * Sends a message via POST /api/chat/stream and reports progress as it
 * happens.  Server-sent events are read from a fetch() body stream, since
 * EventSource can only send GET requests.  Resolves with the final reply.
 */
export async function streamChatMessage(
  payload: ChatRequest,
  onProgress?: (event: ChatProgressEvent) => void,
  onConversation?: (conversationId: string) => void,
): Promise<ChatResponse> {
  const response = await fetch(`${getApiBaseUrl()}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(payload),
  })
  if (!response.ok || !response.body) {
    let detail = `Request failed (${response.status})`
    try {
      const data = await response.json()
      if (typeof data?.detail === 'string') detail = data.detail
    } catch {
      /* not JSON */
    }
    throw new ApiError(detail, { status: response.status })
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let reply: ChatResponse | null = null

  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let boundary = buffer.indexOf('\n\n')
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary)
      buffer = buffer.slice(boundary + 2)
      boundary = buffer.indexOf('\n\n')
      let event = 'message'
      let data = ''
      for (const line of frame.split('\n')) {
        if (line.startsWith('event: ')) event = line.slice(7).trim()
        else if (line.startsWith('data: ')) data += line.slice(6)
      }
      if (!data) continue
      const parsed = JSON.parse(data)
      if (event === 'conversation') onConversation?.(parsed.conversation_id)
      else if (event === 'progress') onProgress?.(parsed as ChatProgressEvent)
      else if (event === 'reply') reply = parsed as ChatResponse
      else if (event === 'error') {
        await reader.cancel().catch(() => undefined)
        throw new ApiError(parsed.detail ?? 'Chat failed', { status: parsed.status ?? null })
      }
    }
  }
  if (!reply) throw new ApiError('The reply stream ended unexpectedly.')
  return reply
}

export async function listConversations(): Promise<ConversationSummary[]> {
  const response = await apiClient.get<ConversationSummary[]>('/chat/conversations')
  return response.data
}

export async function resetConversation(
  conversationId: string,
): Promise<ConversationSummary> {
  const response = await apiClient.post<ConversationSummary>(
    `/chat/${conversationId}/reset`,
  )
  return response.data
}

export async function deleteConversation(conversationId: string): Promise<void> {
  await apiClient.delete(`/chat/${conversationId}`)
}

export async function getConversationTranscript(
  conversationId: string,
): Promise<ConversationTranscript> {
  const response = await apiClient.get<ConversationTranscript>(`/chat/${conversationId}/messages`) 
  return response.data
}
