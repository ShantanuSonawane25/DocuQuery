export interface DocumentRecord {
  id: string
  filename: string
  page_count: number
  chunk_count: number
  created_at: string | null
}

export interface UploadResult {
  id?: string | null
  filename: string
  page_count?: number | null
  chunk_count?: number | null
  created_at?: string | null
  status: 'indexed' | 'duplicate' | 'failed' | string
  error?: string | null
}

export interface Citation {
  citation_id: string
  document_id: string
  filename: string
  page_number: number
  chunk_id: string
  chunk_index: number
  chunk_text: string
  char_start: number
  char_end: number
  similarity_score: number
}

export interface AskResponse {
  answer: string
  citations: Citation[]
  conversation_id: string
}

export interface ConversationSummary {
  conversation_id: string
  title: string
  created_at: string
  updated_at: string
}

export interface ConversationMessage {
  message_id: string
  conversation_id: string
  role: 'user' | 'assistant'
  content: string
  created_at: string
}

export interface Conversation extends ConversationSummary {
  messages: ConversationMessage[]
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations?: Citation[]
  createdAt?: string
  error?: boolean
}
