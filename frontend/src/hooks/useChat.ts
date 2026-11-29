import { useMutation, useQueryClient } from '@tanstack/react-query'
import { streamChatMessage } from '../api/chat'
import type { ChatProgressEvent, ChatRequest } from '../types/chat'
import { CONVERSATIONS_QUERY_KEY } from './useConversation'

export function useSendMessage() {
  const queryClient = useQueryClient()

  return useMutation({
    // Streams progress (tool calls, policy checks) while the agent works.
    mutationFn: ({ payload, onProgress, onConversation }: {
      payload: ChatRequest
      onProgress?: (event: ChatProgressEvent) => void
      /** Called as soon as the server assigns/confirms the conversation id. */
      onConversation?: (conversationId: string) => void
    }) => streamChatMessage(payload, onProgress, onConversation),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: CONVERSATIONS_QUERY_KEY })
    },
  })
}
