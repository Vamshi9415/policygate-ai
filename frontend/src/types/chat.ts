export interface ChatRequest {
  conversation_id: string | null
  message: string
  document_ids?: string[]
}

export interface ChatResponse {
  conversation_id: string
  reply: string
}

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
}

export interface ConversationSummary {
  conversation_id: string
  created_at: string
  message_count: number
}

export interface ConversationTranscript {
  conversation_id: string
  created_at: string
  message_count: number
  messages: ChatMessage[]
  /** Set while a turn is unfinished (e.g. waiting for an approval). */
  pending_message?: string | null
}

/** One progress step streamed by POST /api/chat/stream (never contains
 *  tool arguments or tool output). */
export interface ChatProgressEvent {
  type: 'thinking' | 'tool_call' | 'policy' | 'tool_result' | 'done'
  tool?: string
  step?: number
  allowed?: boolean
  outcome?: string | null
  is_error?: boolean
  duplicate?: boolean
  stop_reason?: string
}