export type DocumentStatus = 'processing' | 'ready' | 'failed'

export interface DocumentInfo {
  document_id: string
  filename: string
  doc_type: string
  size_bytes: number
  status: DocumentStatus
  chunk_count: number
  content_length: number
  detected_language: string | null
  error: string | null
  created_at: string
  updated_at: string
}

export interface UploadResponse extends DocumentInfo {
  duplicate: boolean
  message: string
}
