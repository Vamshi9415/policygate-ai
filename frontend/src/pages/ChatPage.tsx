import { useCallback, useEffect, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  Divider,
  IconButton,
  List,
  ListItemButton,
  ListItemSecondaryAction,
  ListItemText,
  Paper,
  Skeleton,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material'
import AddIcon from '@mui/icons-material/Add'
import AttachFileIcon from '@mui/icons-material/AttachFile'
import DescriptionIcon from '@mui/icons-material/Description'
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutline'
import RefreshIcon from '@mui/icons-material/Refresh'
import SendIcon from '@mui/icons-material/Send'
import SmartToyIcon from '@mui/icons-material/SmartToy'
import PersonIcon from '@mui/icons-material/Person'
import {
  CONVERSATIONS_QUERY_KEY,
  CONVERSATION_TRANSCRIPT_QUERY_KEY,
  useConversationTranscript,
  useDeleteConversation,
  useConversations,
  useResetConversation,
} from '../hooks/useConversation'
import { useSendMessage } from '../hooks/useChat'
import type { ChatProgressEvent } from '../types/chat'
import { useUploadDocument } from '../hooks/useDocuments'
import { ACCEPTED_DOCUMENT_TYPES } from '../api/documents'
import type { ConversationSummary } from '../types/chat'
import type { DocumentInfo } from '../types/documents'

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

interface LocalMessage {
  role: 'user' | 'assistant'
  content: string
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// The backend appends an "[Attached documents]" note (document IDs) to a user
// message so the agent knows which documents to use; hide it in the bubble.
function stripAttachmentNote(content: string) {
  const index = content.indexOf('\n\n[Attached documents]')
  return index === -1 ? content : content.slice(0, index)
}

function formatTime(iso: string) {
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return iso
  }
}

// ---------------------------------------------------------------------------
// Message bubble
// ---------------------------------------------------------------------------

function MessageBubble({ role, content }: { role: 'user' | 'assistant'; content: string }) {
  const isUser = role === 'user'
  return (
    <Box
      sx={{
        display: 'flex',
        justifyContent: isUser ? 'flex-end' : 'flex-start',
        mb: 1.5,
        gap: 1,
        alignItems: 'flex-end',
      }}
    >
      {!isUser && (
        <Box
          sx={{
            width: 30,
            height: 30,
            borderRadius: '50%',
            bgcolor: 'primary.main',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            flexShrink: 0,
            mb: 0.5,
          }}
        >
          <SmartToyIcon sx={{ fontSize: 16, color: '#fff' }} />
        </Box>
      )}
      <Box
        sx={{
          maxWidth: '72%',
          px: 2,
          py: 1.25,
          borderRadius: isUser ? '18px 18px 4px 18px' : '18px 18px 18px 4px',
          bgcolor: isUser ? 'primary.main' : 'background.paper',
          color: isUser ? 'primary.contrastText' : 'text.primary',
          border: isUser ? 'none' : 1,
          borderColor: 'divider',
          boxShadow: '0 1px 3px rgba(0,0,0,0.07)',
          wordBreak: 'break-word',
          whiteSpace: 'pre-wrap',
        }}
      >
        <Typography variant="body2" lineHeight={1.6}>
          {content}
        </Typography>
      </Box>
      {isUser && (
        <Box
          sx={{
            width: 30,
            height: 30,
            borderRadius: '50%',
            bgcolor: 'secondary.main',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            flexShrink: 0,
            mb: 0.5,
          }}
        >
          <PersonIcon sx={{ fontSize: 16, color: '#fff' }} />
        </Box>
      )}
    </Box>
  )
}

// ---------------------------------------------------------------------------
// Streaming indicator (typing dots)
// ---------------------------------------------------------------------------

/** Human-readable label for a streamed progress step. */
function describeProgress(event: ChatProgressEvent): string | null {
  switch (event.type) {
    case 'thinking':
      return 'Thinking…'
    case 'tool_call':
      return event.duplicate
        ? `Reusing earlier result of ${event.tool}`
        : `Checking policy for ${event.tool} (may need approval)…`
    case 'policy':
      return event.allowed ? `Running ${event.tool}…` : `${event.tool} was blocked by policy`
    case 'tool_result':
      return event.is_error ? `${event.tool} returned an error` : `Got result from ${event.tool}`
    default:
      return null
  }
}

function TypingIndicator({ label }: { label?: string | null }) {
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1.5 }}>
      <Box
        sx={{
          width: 30,
          height: 30,
          borderRadius: '50%',
          bgcolor: 'primary.main',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          flexShrink: 0,
        }}
      >
        <SmartToyIcon sx={{ fontSize: 16, color: '#fff' }} />
      </Box>
      <Box
        sx={{
          px: 2,
          py: 1.25,
          borderRadius: '18px 18px 18px 4px',
          bgcolor: 'background.paper',
          border: 1,
          borderColor: 'divider',
          display: 'flex',
          alignItems: 'center',
          gap: 0.5,
        }}
      >
        {[0, 1, 2].map((i) => (
          <Box
            key={i}
            sx={{
              width: 6,
              height: 6,
              borderRadius: '50%',
              bgcolor: 'text.disabled',
              animation: 'pulse 1.2s ease-in-out infinite',
              animationDelay: `${i * 0.2}s`,
              '@keyframes pulse': {
                '0%, 100%': { opacity: 0.3, transform: 'scale(0.8)' },
                '50%': { opacity: 1, transform: 'scale(1)' },
              },
            }}
          />
        ))}
        {label && (
          <Typography variant="caption" color="text.secondary" sx={{ ml: 1 }}>
            {label}
          </Typography>
        )}
      </Box>
    </Box>
  )
}

// ---------------------------------------------------------------------------
// Conversation list item
// ---------------------------------------------------------------------------

function ConversationItem({
  conv,
  selected,
  onSelect,
  onDelete,
  onReset,
}: {
  conv: ConversationSummary
  selected: boolean
  onSelect: () => void
  onDelete: () => void
  onReset: () => void
}) {
  return (
    <ListItemButton
      selected={selected}
      onClick={onSelect}
      dense
      sx={{
        borderRadius: 1.5,
        mb: 0.5,
        pr: 7,
        '&.Mui-selected': {
          bgcolor: 'primary.50',
          '&:hover': { bgcolor: 'primary.100' },
        },
      }}
    >
      <ListItemText
        primary={
          <Typography variant="body2" fontWeight={selected ? 600 : 400} noWrap>
            {conv.conversation_id.slice(0, 8)}…
          </Typography>
        }
        secondary={
          <Typography variant="caption" color="text.disabled" noWrap>
            {formatTime(conv.created_at)} · {conv.message_count} msg
          </Typography>
        }
      />
      <ListItemSecondaryAction>
        <Tooltip title="Reset conversation">
          <IconButton size="small" onClick={(e) => { e.stopPropagation(); onReset() }}>
            <RefreshIcon fontSize="small" />
          </IconButton>
        </Tooltip>
        <Tooltip title="Delete conversation">
          <IconButton size="small" color="error" onClick={(e) => { e.stopPropagation(); onDelete() }}>
            <DeleteOutlineIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </ListItemSecondaryAction>
    </ListItemButton>
  )
}

// ---------------------------------------------------------------------------
// Main ChatPage
// ---------------------------------------------------------------------------

export default function ChatPage() {
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null)
  const [messages, setMessages] = useState<LocalMessage[]>([])
  const [input, setInput] = useState('')
  // Documents uploaded in this chat that will be attached to the next message.
  const [attachments, setAttachments] = useState<DocumentInfo[]>([])
  const [uploadError, setUploadError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const bottomRef = useRef<HTMLDivElement>(null)
  const queryClient = useQueryClient()

  const { data: conversations, isLoading: convsLoading } = useConversations()
  const transcriptQuery = useConversationTranscript(activeConversationId)
  const sendMutation = useSendMessage()
  const [progressLabel, setProgressLabel] = useState<string | null>(null)
  const uploadMutation = useUploadDocument()
  const resetMutation = useResetConversation()
  const deleteMutation = useDeleteConversation()

  // Auto-scroll to bottom whenever messages change or typing indicator appears
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, sendMutation.isPending])

  useEffect(() => {
    if (!activeConversationId) {
      setMessages([])
      return
    }

    if (transcriptQuery.data) {
      setMessages(
        transcriptQuery.data.messages.map((message) => ({
          role: message.role,
          content: message.role === 'user' ? stripAttachmentNote(message.content) : message.content,
        })),
      )
    }
  }, [activeConversationId, transcriptQuery.data])

  const handleNewConversation = useCallback(() => {
    setActiveConversationId(null)
    setMessages([])
    setInput('')
    setAttachments([])
    setUploadError(null)
  }, [])

  const handleFileSelected = useCallback(
    async (event: React.ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0]
      event.target.value = '' // allow re-selecting the same file
      if (!file) return

      setUploadError(null)
      try {
        const doc = await uploadMutation.mutateAsync(file)
        if (doc.status !== 'ready') {
          setUploadError(doc.message || `Processing failed for ${doc.filename}.`)
          return
        }
        setAttachments((prev) =>
          prev.some((d) => d.document_id === doc.document_id) ? prev : [...prev, doc],
        )
        const chunks = `${doc.chunk_count} chunk${doc.chunk_count === 1 ? '' : 's'}`
        setMessages((prev) => [
          ...prev,
          {
            role: 'assistant',
            content: doc.duplicate
              ? `"${doc.filename}" was already uploaded and is ready. Ask me anything about it.`
              : `"${doc.filename}" was ingested successfully (${chunks} indexed). Ask me anything about it.`,
          },
        ])
      } catch (err: unknown) {
        setUploadError(err instanceof Error ? err.message : 'Upload failed.')
      }
    },
    [uploadMutation],
  )

  const handleSelectConversation = useCallback((conv: ConversationSummary) => {
    setActiveConversationId(conv.conversation_id)
  }, [])

  const handleSend = useCallback(async () => {
    const text = input.trim()
    if (!text || sendMutation.isPending) return

    const userMsg: LocalMessage = { role: 'user', content: text }
    setMessages((prev) => [...prev, userMsg])
    setInput('')

    try {
      setProgressLabel('Thinking…')
      const result = await sendMutation.mutateAsync({
        payload: {
          conversation_id: activeConversationId,
          message: text,
          document_ids: attachments.map((doc) => doc.document_id),
        },
        onProgress: (event) => setProgressLabel(describeProgress(event)),
        // A new chat learns its id before the reply, so a failed turn still
        // leaves the user in the right conversation.
        onConversation: (id) => {
          if (!activeConversationId) setActiveConversationId(id)
        },
      })
      // The IDs are now part of the conversation history.
      setAttachments([])
      // If this was a new conversation, pin the returned ID
      if (!activeConversationId) {
        setActiveConversationId(result.conversation_id)
      }
      await queryClient.invalidateQueries({
        queryKey: [...CONVERSATION_TRANSCRIPT_QUERY_KEY, result.conversation_id],
      })
      const assistantMsg: LocalMessage = {
        role: 'assistant',
        content: result.reply,
      }
      setMessages((prev) => [...prev, assistantMsg])
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Failed to send message.'
      const errorMsg: LocalMessage = {
        role: 'assistant',
        content: `⚠️ Error: ${message}`,
      }
      setMessages((prev) => [...prev, errorMsg])
    } finally {
      setProgressLabel(null)
    }
  }, [activeConversationId, attachments, queryClient, input, sendMutation])

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault()
        handleSend()
      }
    },
    [handleSend],
  )

  const handleReset = useCallback(
    async (id: string) => {
      await resetMutation.mutateAsync(id)
      await queryClient.invalidateQueries({ queryKey: [...CONVERSATION_TRANSCRIPT_QUERY_KEY, id] })
      await queryClient.invalidateQueries({ queryKey: CONVERSATIONS_QUERY_KEY })
      if (activeConversationId === id) {
        setMessages([])
      }
    },
    [activeConversationId, queryClient, resetMutation],
  )

  const handleDelete = useCallback(
    async (id: string) => {
      await deleteMutation.mutateAsync(id)
      await queryClient.invalidateQueries({ queryKey: [...CONVERSATION_TRANSCRIPT_QUERY_KEY, id] })
      await queryClient.invalidateQueries({ queryKey: CONVERSATIONS_QUERY_KEY })
      if (activeConversationId === id) {
        setActiveConversationId(null)
        setMessages([])
      }
    },
    [activeConversationId, deleteMutation, queryClient],
  )

  const isLoadingTranscript = Boolean(activeConversationId) && transcriptQuery.isFetching && messages.length === 0
  const isEmpty = messages.length === 0 && !sendMutation.isPending && !isLoadingTranscript

  return (
    <Box sx={{ display: 'flex', height: 'calc(100vh - 128px)', gap: 0, overflow: 'hidden' }}>
      {/* ------------------------------------------------------------------ */}
      {/* Conversation sidebar                                                 */}
      {/* ------------------------------------------------------------------ */}
      <Paper
        variant="outlined"
        sx={{
          width: 260,
          flexShrink: 0,
          display: { xs: 'none', md: 'flex' },
          flexDirection: 'column',
          borderRadius: 2,
          overflow: 'hidden',
          mr: 2,
        }}
      >
        <Box sx={{ p: 1.5, display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <Typography variant="subtitle2" fontWeight={700}>
            Conversations
          </Typography>
          <Tooltip title="New conversation">
            <IconButton size="small" color="primary" onClick={handleNewConversation}>
              <AddIcon fontSize="small" />
            </IconButton>
          </Tooltip>
        </Box>
        <Divider />
        <Box sx={{ flex: 1, overflowY: 'auto', p: 1 }}>
          {convsLoading ? (
            [1, 2, 3].map((i) => (
              <Skeleton key={i} height={52} sx={{ borderRadius: 1.5, mb: 0.5 }} />
            ))
          ) : !conversations?.length ? (
            <Box sx={{ p: 2, textAlign: 'center' }}>
              <Typography variant="body2" color="text.disabled">
                No conversations yet.
              </Typography>
              <Typography variant="caption" color="text.disabled">
                Send a message to start.
              </Typography>
            </Box>
          ) : (
            <List disablePadding>
              {conversations.map((conv) => (
                <ConversationItem
                  key={conv.conversation_id}
                  conv={conv}
                  selected={conv.conversation_id === activeConversationId}
                  onSelect={() => handleSelectConversation(conv)}
                  onDelete={() => handleDelete(conv.conversation_id)}
                  onReset={() => handleReset(conv.conversation_id)}
                />
              ))}
            </List>
          )}
        </Box>
      </Paper>

      {/* ------------------------------------------------------------------ */}
      {/* Main chat area                                                       */}
      {/* ------------------------------------------------------------------ */}
      <Box
        sx={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          minWidth: 0,
          gap: 1,
        }}
      >
        {/* Chat header */}
        <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', mb: 0.5 }}>
          <Box>
            <Typography variant="h6" fontWeight={700}>
              {activeConversationId
                ? `Conversation ${activeConversationId.slice(0, 8)}…`
                : 'New Conversation'}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              Guarded agent · policy-checked tools · attach documents with the paperclip
            </Typography>
          </Box>
          <Button
            size="small"
            startIcon={<AddIcon />}
            onClick={handleNewConversation}
            variant="outlined"
            sx={{ display: { xs: 'inline-flex', md: 'none' } }}
          >
            New
          </Button>
        </Box>

        {/* Messages area */}
        <Paper
          variant="outlined"
          sx={{
            flex: 1,
            overflowY: 'auto',
            p: 2,
            borderRadius: 2,
            bgcolor: 'grey.50',
            display: 'flex',
            flexDirection: 'column',
          }}
        >
          {isEmpty && (
            <Box
              sx={{
                flex: 1,
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                gap: 1.5,
                color: 'text.disabled',
              }}
            >
              <SmartToyIcon sx={{ fontSize: 48 }} />
              <Typography variant="body1" fontWeight={600}>
                Start a conversation
              </Typography>
              <Typography variant="body2" color="text.disabled" textAlign="center">
                Type a message below to interact with the guarded agent.
                <br />
                Policy rules will be applied to every request.
              </Typography>
            </Box>
          )}

          {isLoadingTranscript && (
            <Box sx={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <Typography variant="body2" color="text.disabled">
                Loading conversation history…
              </Typography>
            </Box>
          )}

          {messages.map((msg, i) => (
            <MessageBubble key={i} role={msg.role} content={msg.content} />
          ))}

          {sendMutation.isPending && <TypingIndicator label={progressLabel} />}

          {/* Scroll anchor */}
          <div ref={bottomRef} />
        </Paper>

        {/* Error alert */}
        {sendMutation.isError && (
          <Alert
            severity="error"
            variant="outlined"
            onClose={() => sendMutation.reset()}
            sx={{ py: 0.5 }}
          >
            {sendMutation.error?.message}
          </Alert>
        )}

        {/* Upload feedback */}
        {uploadError && (
          <Alert severity="error" variant="outlined" onClose={() => setUploadError(null)} sx={{ py: 0.5 }}>
            {uploadError}
          </Alert>
        )}
        {uploadMutation.isPending && (
          <Alert severity="info" variant="outlined" icon={<CircularProgress size={16} />} sx={{ py: 0.5 }}>
            Uploading and indexing document…
          </Alert>
        )}
        {attachments.length > 0 && (
          <Box sx={{ display: 'flex', gap: 0.75, flexWrap: 'wrap' }} aria-label="Attached documents">
            {attachments.map((doc) => (
              <Chip
                key={doc.document_id}
                size="small"
                icon={<DescriptionIcon />}
                label={doc.filename}
                onDelete={() =>
                  setAttachments((prev) => prev.filter((d) => d.document_id !== doc.document_id))
                }
              />
            ))}
          </Box>
        )}

        {/* Input row */}
        <Box sx={{ display: 'flex', gap: 1 }}>
          <input
            ref={fileInputRef}
            type="file"
            hidden
            accept={ACCEPTED_DOCUMENT_TYPES}
            onChange={handleFileSelected}
            data-testid="document-file-input"
          />
          <Tooltip title="Upload a document (PDF, DOCX, PPTX, XLSX, CSV, TXT, HTML, image)">
            <span>
              <IconButton
                onClick={() => fileInputRef.current?.click()}
                disabled={uploadMutation.isPending || sendMutation.isPending}
                aria-label="Upload document"
                sx={{ border: 1, borderColor: 'divider', borderRadius: 2 }}
              >
                <AttachFileIcon />
              </IconButton>
            </span>
          </Tooltip>
          <TextField
            fullWidth
            multiline
            maxRows={4}
            size="small"
            placeholder="Message the guarded agent… (Enter to send, Shift+Enter for newline)"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={sendMutation.isPending}
            sx={{ '& .MuiOutlinedInput-root': { borderRadius: 2 } }}
            inputProps={{ 'aria-label': 'Message input' }}
          />
          <Tooltip title="Send (Enter)">
            <span>
              <Button
                variant="contained"
                onClick={handleSend}
                disabled={!input.trim() || sendMutation.isPending}
                sx={{ borderRadius: 2, minWidth: 48, px: 1.5 }}
                aria-label="Send message"
              >
                {sendMutation.isPending ? (
                  <CircularProgress size={20} color="inherit" />
                ) : (
                  <SendIcon />
                )}
              </Button>
            </span>
          </Tooltip>
        </Box>
      </Box>
    </Box>
  )
}
