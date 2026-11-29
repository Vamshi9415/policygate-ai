import { apiClient } from './client'
import type { DocumentInfo, UploadResponse } from '../types/documents'

// Ingestion extracts, chunks, embeds and indexes the file before responding.
const UPLOAD_TIMEOUT_MS = 600_000

export const ACCEPTED_DOCUMENT_TYPES =
  '.pdf,.docx,.pptx,.xlsx,.csv,.txt,.html,.htm,.png,.jpg,.jpeg'

export async function uploadDocument(file: File): Promise<UploadResponse> {
  const form = new FormData()
  form.append('file', file)
  const response = await apiClient.post<UploadResponse>('/documents', form, {
    timeout: UPLOAD_TIMEOUT_MS,
  })
  return response.data
}

export async function listDocuments(): Promise<DocumentInfo[]> {
  const response = await apiClient.get<DocumentInfo[]>('/documents')
  return response.data
}

export async function deleteDocument(documentId: string): Promise<void> {
  await apiClient.delete(`/documents/${documentId}`)
}
