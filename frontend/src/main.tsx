import { useCallback, useEffect, useRef, useState, type ChangeEvent, type DragEvent, type FormEvent, type KeyboardEvent, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { api, ApiError, errorMessage } from './api'
import type { ChatMessage, ConversationSummary, DocumentRecord, UploadResult } from './types'
import './style.css'

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const common = { width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.8, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const, 'aria-hidden': true as const }
  const paths: Record<string, ReactNode> = {
    plus: <><path d="M12 5v14M5 12h14" /></>,
    upload: <><path d="M12 16V4m-5 5 5-5 5 5" /><path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" /></>,
    file: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" /><path d="M14 2v6h6M8 13h8M8 17h8" /></>,
    trash: <><path d="M3 6h18M8 6V4h8v2m3 0-1 14H6L5 6m4 4v6m6-6v6" /></>,
    message: <><path d="M21 11.5a8.4 8.4 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.4 8.4 0 0 1-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8A8.5 8.5 0 0 1 8.7 3.9a8.4 8.4 0 0 1 3.8-.9h.5a8.5 8.5 0 0 1 8 8z" /></>,
    send: <><path d="m22 2-7 20-4-9-9-4Z" /><path d="M22 2 11 13" /></>,
    close: <><path d="m18 6-12 12M6 6l12 12" /></>,
    search: <><circle cx="11" cy="11" r="7" /><path d="m20 20-4-4" /></>,
    menu: <><path d="M4 6h16M4 12h16M4 18h16" /></>,
    spark: <><path d="m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Z" /><path d="m19 14 .9 2.1L22 17l-2.1.9L19 20l-.9-2.1L16 17l2.1-.9L19 14Z" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    chevron: <path d="m6 9 6 6 6-6" />,
  }
  return <svg {...common}>{paths[name] ?? paths.file}</svg>
}

function AnswerContent({ content }: { content: string }) {
  const inline = (text: string): ReactNode[] => text.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g).filter(Boolean).map((part, index) => {
    if (part.startsWith('`')) return <code key={index}>{part.slice(1, -1)}</code>
    if (part.startsWith('**')) return <strong key={index}>{part.slice(2, -2)}</strong>
    if (part.startsWith('*')) return <em key={index}>{part.slice(1, -1)}</em>
    return part
  })
  const blocks = content.split(/```([^\n]*)\n([\s\S]*?)```/g)
  const rendered: ReactNode[] = []
  for (let index = 0; index < blocks.length; index += 3) {
    const prose = blocks[index] ?? ''
    if (prose.trim()) {
      const lines = prose.trim().split('\n')
      let list: string[] = []
      let listType = ''
      let paragraph: string[] = []
      const flush = () => {
        if (!list.length) return
        const items = list.map((item, itemIndex) => <li key={itemIndex}>{inline(item)}</li>)
        rendered.push(listType === 'ordered' ? <ol key={`list-${index}-${rendered.length}`}>{items}</ol> : <ul key={`list-${index}-${rendered.length}`}>{items}</ul>)
        list = []
      }
      const flushParagraph = (lineIndex: number) => {
        if (paragraph.length) rendered.push(<p key={`p-${index}-${lineIndex}`}>{inline(paragraph.join(' '))}</p>)
        paragraph = []
      }
      lines.forEach((line, lineIndex) => {
        const match = line.match(/^\s*(?:([-*])\s+|(\d+)\.\s+)(.*)$/)
        if (match) {
          flushParagraph(lineIndex)
          const nextType = match[2] ? 'ordered' : 'unordered'
          if (list.length && listType !== nextType) flush()
          listType = nextType
          list.push(match[3])
          return
        }
        flush()
        if (!line.trim()) {
          flushParagraph(lineIndex)
          return
        }
        const heading = line.match(/^(#{1,4})\s+(.+)$/)
        if (heading) {
          flushParagraph(lineIndex)
          const level = heading[1].length
          rendered.push(level <= 2 ? (level === 1 ? <h2 key={`h-${index}-${lineIndex}`}>{inline(heading[2])}</h2> : <h3 key={`h-${index}-${lineIndex}`}>{inline(heading[2])}</h3>) : <h4 key={`h-${index}-${lineIndex}`}>{inline(heading[2])}</h4>)
        } else paragraph.push(line.trim())
      })
      flush()
      flushParagraph(lines.length)
    }
    if (index + 1 < blocks.length) rendered.push(<pre key={`code-${index}`}><code>{blocks[index + 2]}</code></pre>)
  }
  return <div className="answer-content">{rendered}</div>
}

function App() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([])
  const [conversations, setConversations] = useState<ConversationSummary[]>([])
  const [conversationId, setConversationId] = useState<string | null>(null)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [selectedDocs, setSelectedDocs] = useState<string[]>([])
  const [question, setQuestion] = useState('')
  const [conversationSearch, setConversationSearch] = useState('')
  const [loading, setLoading] = useState(false)
  const [streamingMessageId, setStreamingMessageId] = useState<string | null>(null)
  const [expandedSources, setExpandedSources] = useState<Set<string>>(() => new Set())
  const [historyLoading, setHistoryLoading] = useState(true)
  const [docsLoading, setDocsLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [uploadResults, setUploadResults] = useState<UploadResult[]>([])
  const [dragging, setDragging] = useState(false)
  const [notice, setNotice] = useState('')
  const [fatalError, setFatalError] = useState('')
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [busyDelete, setBusyDelete] = useState<string | null>(null)
  const [loadingConversation, setLoadingConversation] = useState(false)
  const [failedAsk, setFailedAsk] = useState<{ question: string; conversationId: string | null; startedAt: number } | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const textarea = useRef<HTMLTextAreaElement>(null)
  const bottom = useRef<HTMLDivElement>(null)
  const navigationSequence = useRef(0)
  const askSequence = useRef(0)

  const refreshDocuments = useCallback(async () => {
    setDocsLoading(true)
    try { setDocuments(await api.documents()); setFatalError('') }
    catch (error) { setFatalError(errorMessage(error)) }
    finally { setDocsLoading(false) }
  }, [])
  const refreshConversations = useCallback(async () => {
    setHistoryLoading(true)
    try { setConversations(await api.conversations()) }
    catch (error) { setFatalError((previous) => previous || errorMessage(error)) }
    finally { setHistoryLoading(false) }
  }, [])

  useEffect(() => { void refreshDocuments(); void refreshConversations() }, [refreshDocuments, refreshConversations])
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }) }, [messages, loading])

  const startNewChat = () => {
    navigationSequence.current += 1
    askSequence.current += 1
    setLoading(false)
    setStreamingMessageId(null)
    setExpandedSources(new Set())
    setConversationId(null); setMessages([]); setFailedAsk(null); setLoadingConversation(false); setNotice(''); setSidebarOpen(false); textarea.current?.focus()
  }
  const openConversation = async (id: string) => {
    const sequence = ++navigationSequence.current
    askSequence.current += 1
    setLoading(false)
    setStreamingMessageId(null)
    setExpandedSources(new Set())
    setSidebarOpen(false)
    setLoadingConversation(true)
    setConversationId(id)
    setMessages([])
    setFailedAsk(null)
    setNotice('')
    try {
      const conversation = await api.conversation(id)
      if (sequence !== navigationSequence.current) return
      setConversationId(conversation.conversation_id)
      setMessages(conversation.messages.map((message) => ({ id: message.message_id, role: message.role, content: message.content, createdAt: message.created_at })))
    } catch (error) { if (sequence === navigationSequence.current) setNotice(errorMessage(error)) }
    finally { if (sequence === navigationSequence.current) setLoadingConversation(false) }
  }

  const uploadFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList)
    if (!files.length) return
    setUploadResults([])
    const pdfFiles = files.filter((file) => file.name.toLowerCase().endsWith('.pdf') || file.type === 'application/pdf')
    const invalidFiles: UploadResult[] = files.filter((file) => !pdfFiles.includes(file)).map((file) => ({ filename: file.name, status: 'failed', error: 'Choose a PDF file.' }))
    if (!pdfFiles.length) { setUploadResults(invalidFiles); return }
    setUploading(true); setUploadProgress(0)
    try {
      const results = await api.upload(pdfFiles, setUploadProgress)
      setUploadResults([...invalidFiles, ...results])
      if (results.some((result) => result.status === 'indexed')) await refreshDocuments()
    } catch (error) {
      const partial = error as ApiError & { results?: UploadResult[] }
      setUploadResults([...invalidFiles, ...(partial.results ?? pdfFiles.map((file) => ({ filename: file.name, status: 'failed', error: errorMessage(error) })))])
    } finally { setUploading(false); setUploadProgress(100) }
  }
  const onFileChange = (event: ChangeEvent<HTMLInputElement>) => { if (event.target.files) void uploadFiles(event.target.files); event.target.value = '' }
  const onDrop = (event: DragEvent<HTMLElement>) => { event.preventDefault(); setDragging(false); void uploadFiles(event.dataTransfer.files) }

  const removeDocument = async (id: string) => {
    setBusyDelete(id)
    try {
      await api.deleteDocument(id)
      setDocuments((current) => current.filter((document) => document.id !== id))
      setSelectedDocs((current) => current.filter((selected) => selected !== id))
      setNotice('Document removed from your library.')
    } catch (error) { setNotice(errorMessage(error)); await refreshDocuments() }
    finally { setBusyDelete(null) }
  }
  const removeConversation = async (id: string) => {
    setBusyDelete(id)
    try {
      await api.deleteConversation(id)
      setConversations((current) => current.filter((conversation) => conversation.conversation_id !== id))
      if (conversationId === id) startNewChat()
    } catch (error) { setNotice(errorMessage(error)) }
    finally { setBusyDelete(null) }
  }

  const findRecentSavedExchange = async (failed: { question: string; conversationId: string | null; startedAt: number }) => {
    const hasRecentExchange = (messages: { role: string; content: string; created_at: string }[]) => messages.some((message, index) =>
      message.role === 'user' && message.content === failed.question &&
      Date.parse(message.created_at) >= failed.startedAt - 5000 &&
      messages[index + 1]?.role === 'assistant',
    )
    if (failed.conversationId) {
      try {
        const conversation = await api.conversation(failed.conversationId)
        return hasRecentExchange(conversation.messages) ? conversation : null
      } catch (error) {
        if (error instanceof ApiError && error.status === 404) return null
        throw error
      }
    }
    const normalizedQuestion = failed.question.trim().replace(/\s+/g, ' ')
    const title = normalizedQuestion.length <= 80 ? normalizedQuestion : `${normalizedQuestion.slice(0, 77).trimEnd()}...`
    const possible = (await api.conversations()).filter((item) =>
      item.title === title && Date.parse(item.created_at) >= failed.startedAt - 60_000,
    )
    for (const summary of possible) {
      const conversation = await api.conversation(summary.conversation_id)
      if (hasRecentExchange(conversation.messages)) return conversation
    }
    return null
  }

  const sendQuestion = async (event?: FormEvent) => {
    event?.preventDefault()
    const text = question.trim()
    if (!text || loading || loadingConversation) return
    const retry = failedAsk?.question === text ? failedAsk : null
    const requestConversationId = conversationId
    const requestDocumentIds = [...selectedDocs]
    const sequence = navigationSequence.current
    const askId = ++askSequence.current
    setLoading(true); setNotice('')
    try {
      if (retry) {
        const saved = await findRecentSavedExchange(retry)
        if (saved) {
          if (sequence === navigationSequence.current) {
            setConversationId(saved.conversation_id)
            setMessages(saved.messages.map((message) => ({ id: message.message_id, role: message.role, content: message.content, createdAt: message.created_at })))
            setQuestion('')
            setFailedAsk(null)
            setNotice('That exchange was already saved, so it was restored without sending it again.')
          }
          void refreshConversations()
          return
        }
      }
      const userMessage: ChatMessage = { id: crypto.randomUUID(), role: 'user', content: text }
      const assistantMessage: ChatMessage = { id: crypto.randomUUID(), role: 'assistant', content: '' }
      setStreamingMessageId(assistantMessage.id)
      if (sequence === navigationSequence.current) {
        setMessages((current) => {
          if (!retry) return [...current, userMessage, assistantMessage]
          const failedIndex = current.reduce((last, message, index) => message.role === 'assistant' && message.error ? index : last, -1)
          const clean = failedIndex >= 0 ? current.filter((_, index) => index !== failedIndex && !(index === failedIndex - 1 && current[index]?.role === 'user' && current[index].content === text)) : current
          return [...clean, userMessage, assistantMessage]
        })
        setQuestion('')
      }
      const startedAt = Date.now()
      try {
        const response = await api.askStream(
          text,
          requestConversationId,
          requestDocumentIds,
          (citations) => {
            if (sequence === navigationSequence.current) {
              setMessages((current) => current.map((message) => message.id === assistantMessage.id ? { ...message, citations } : message))
            }
          },
          (content) => {
            if (sequence === navigationSequence.current) {
              setMessages((current) => current.map((message) => message.id === assistantMessage.id ? { ...message, content: message.content + content } : message))
            }
          },
        )
        void refreshConversations()
        if (sequence !== navigationSequence.current) return
        setConversationId(response.conversation_id)
        setMessages((current) => current.map((message) => message.id === assistantMessage.id ? { ...message, content: response.answer, citations: response.citations } : message))
        setFailedAsk(null)
      } catch (error) {
        if (sequence !== navigationSequence.current) {
          setQuestion((current) => current || text)
          setFailedAsk({ question: text, conversationId: requestConversationId, startedAt })
          setNotice('A previous request failed while you were switching conversations. Its question is back in the composer.')
          return
        }
        setMessages((current) => current.map((message) => message.id === assistantMessage.id ? { ...message, content: errorMessage(error), error: true } : message))
        setQuestion(text)
        setFailedAsk({ question: text, conversationId: requestConversationId, startedAt })
        setNotice('')
      }
    } catch (error) {
      if (sequence === navigationSequence.current) {
        setQuestion(text)
        setNotice(`Could not check whether that exchange was saved. ${errorMessage(error)} Please retry after the connection is restored.`)
      }
    } finally {
      if (askId === askSequence.current) {
        setLoading(false)
        setStreamingMessageId(null)
      }
    }
  }
  const onQuestionKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void sendQuestion() }
  }

  return <div className="app-shell" onDragOver={(event) => { event.preventDefault(); setDragging(true) }} onDragLeave={(event) => { if (event.target === event.currentTarget) setDragging(false) }} onDrop={onDrop}>
    {dragging && <div className="drop-overlay" aria-live="polite"><div className="drop-card"><span className="drop-icon"><Icon name="upload" size={28} /></span><strong>Drop PDFs to add them</strong><span>They’ll be indexed into your library</span></div></div>}
    <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setSidebarOpen(false)} hidden={!sidebarOpen} />
    <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`} aria-label="Application sidebar">
      <div className="brand"><div className="brand-mark"><Icon name="spark" size={20} /></div><div><strong>DocuQuery</strong><span>Document intelligence</span></div><button className="icon-button button-icon sidebar-close" aria-label="Close menu" onClick={() => setSidebarOpen(false)}><Icon name="close" /></button></div>
      <button className="new-chat button-secondary" onClick={startNewChat}><Icon name="plus" /><span>New conversation</span><kbd>⌘ K</kbd></button>
      <div className="side-tools"><label className="conversation-search"><Icon name="search" size={16} /><input id="conversation-search" type="search" value={conversationSearch} placeholder="Search conversations..." aria-label="Search conversations" onChange={(event) => setConversationSearch(event.target.value)} /></label><button className="library-nav button-secondary" onClick={() => document.getElementById('document-library')?.classList.toggle('library-open')}><Icon name="file" size={16} />Document library <span className="count-badge" aria-label={`${documents.length} documents`}>{documents.length}</span></button></div>
      <section className="history-section"><div className="section-heading"><span>RECENT CONVERSATIONS</span><span className="count-badge" aria-label={`${conversations.length} conversations`}>{conversations.length}</span></div>
        <div className="history-list">{historyLoading ? <div className="side-loading"><span className="mini-spinner" />Loading conversations</div> : conversations.length === 0 ? <div className="side-empty">Your conversations will appear here.</div> : conversations.filter((item) => item.title.toLowerCase().includes(conversationSearch.trim().toLowerCase())).map((conversation) => <div className={`history-item ${conversationId === conversation.conversation_id ? 'active' : ''}`} key={conversation.conversation_id}><button className="history-open button-ghost" onClick={() => void openConversation(conversation.conversation_id)} title={conversation.title} aria-label={conversation.title}><Icon name="message" size={16} /><span>{conversation.title}</span></button><button className="history-delete icon-button button-icon" aria-label={`Delete ${conversation.title}`} disabled={busyDelete === conversation.conversation_id} onClick={() => void removeConversation(conversation.conversation_id)}><Icon name="trash" size={15} /></button></div>)}</div>
      </section>
      <div className="sidebar-bottom"><div className="workspace-note"><span className="workspace-avatar">D</span><span><strong>DocuQuery</strong><small>Private workspace</small></span><i className="ready-dot" /></div></div>
    </aside>

    <main className="main-area">
      <header className="topbar"><button className="icon-button button-icon mobile-menu" aria-label="Open menu" onClick={() => setSidebarOpen(true)}><Icon name="menu" /></button><div className="breadcrumb"><strong>{conversationId ? conversations.find((item) => item.conversation_id === conversationId)?.title ?? 'Conversation' : 'DocuQuery AI'} <span className="model-caret">⌄</span></strong></div></header>
      {fatalError && <div role="alert" className="global-error"><span>{fatalError}</span><button onClick={() => { setFatalError(''); void refreshDocuments(); void refreshConversations() }}>Retry</button></div>}
      {notice && <div role="status" className="notice"><span>{notice}</span>{failedAsk?.question === question.trim() && <button className="retry-notice button-secondary" disabled={loading} onClick={() => void sendQuestion()}>Retry question</button>}<button className="icon-button button-icon" aria-label="Dismiss notification" onClick={() => setNotice('')}><Icon name="close" size={15} /></button></div>}
      <div className={`workspace ${messages.length ? 'workspace-chatting' : ''}`}>
        <div className="chat-column">
          {loadingConversation ? <div className="conversation-loading"><span className="loader" />Opening conversation…</div> : messages.length === 0 ? <section className="welcome"><div className="welcome-orbit"><div className="welcome-spark"><Icon name="spark" size={25} /></div><span className="orbit-dot dot-one" /><span className="orbit-dot dot-two" /></div><div className="eyebrow"><span /> YOUR RESEARCH ASSISTANT</div><h1>Your documents,<br /><em>understood.</em></h1><p className="welcome-copy">Bring your PDFs into one thoughtful workspace. Ask a question and get clear answers with sources you can trace back to the page.</p>
            <div className="starter-prompts"><button className="button-ghost" onClick={() => setQuestion('What are the main ideas in my documents?')}><span>✧</span> Summarize documents</button><button className="button-ghost" onClick={() => setQuestion('What evidence supports the key conclusions?')}><span>⌕</span> Find key evidence</button><button className="button-ghost" onClick={() => setQuestion('Compare the main arguments across my documents.')}><span>◈</span> Compare ideas</button><button className="button-ghost" onClick={() => document.getElementById('document-library')?.classList.add('library-open')}><span>＋</span> Add Documents</button></div><div className="welcome-stats"><span><strong>{documents.length}</strong> {documents.length === 1 ? 'document' : 'documents'} in your library</span><span><i /> Workspace ready</span></div></section> : <section className="message-list" aria-live="polite">{messages.map((message) => {
            const hasSources = message.role === 'assistant' && !message.error && message.id !== streamingMessageId && Boolean(message.content.trim()) && Boolean(message.citations?.length)
            const sourcesExpanded = expandedSources.has(message.id)
            return <article className={`message-row ${message.role} ${message.error ? 'message-error' : ''}`} key={message.id}><div className={`avatar ${message.role === 'assistant' ? 'assistant-avatar' : 'user-avatar'}`}>
              {message.role === 'assistant' ? <Icon name="spark" size={16} /> : 'Y'}
            </div><div className="message-body"><div className="message-meta"><strong>{message.role === 'assistant' ? 'DocuQuery' : 'You'}</strong>{message.createdAt && <time>{new Date(message.createdAt).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}</time>}</div>
              {message.error ? <div className="assistant-error" role="alert"><span>{message.content || 'That answer could not be completed.'}</span><button className="inline-retry button-secondary" type="button" disabled={loading} onClick={() => void sendQuestion()}>Retry question</button></div> : message.role === 'assistant' ? (message.id === streamingMessageId && !message.content ? <div className="thinking-state" role="status" aria-live="polite"><div className="thinking-orb" aria-hidden="true"><i className="orb-core" /><i className="orb-particle particle-one" /><i className="orb-particle particle-two" /><i className="orb-particle particle-three">✦</i></div><div className="thinking-copy"><strong>Working through your documents<span className="thinking-ellipsis" aria-hidden="true">…</span></strong><span>Your answer will appear here as it’s generated.</span></div><div className="thinking-dots" aria-hidden="true"><i /><i /><i /></div></div> : <AnswerContent content={message.content} />) : <div className="message-content">{message.content}</div>}
              {message.id === streamingMessageId && loading && message.content && <span className="streaming-cursor" aria-label="Generating answer" />}{hasSources && <section className={`sources ${sourcesExpanded ? 'sources-open' : ''}`} aria-label="Sources for this answer"><button className="sources-toggle button-secondary" type="button" aria-expanded={sourcesExpanded} aria-controls={`sources-${message.id}`} onClick={() => setExpandedSources((current) => { const next = new Set(current); if (next.has(message.id)) next.delete(message.id); else next.add(message.id); return next })}><Icon name="file" size={16} /><span>Sources</span><small>{message.citations!.length} {message.citations!.length === 1 ? 'reference' : 'references'}</small><Icon name="chevron" size={16} /></button><div className="sources-panel" id={`sources-${message.id}`} aria-hidden={!sourcesExpanded}><div className="sources-panel-inner"><div className="source-grid">{message.citations!.map((citation) => <div className="source-card" key={citation.citation_id}><div className="source-card-top"><span className="source-label">{citation.citation_id}</span><span className="page-tag">Page {citation.page_number}</span></div><strong title={citation.filename}>{citation.filename}</strong><p>{citation.chunk_text}</p></div>)}</div></div></div></section>}</div></article>
          })}<div ref={bottom} /></section>}
            <div className={`composer-wrap ${messages.length ? 'composer-chat' : ''}`}><form className="composer" onSubmit={sendQuestion}><textarea ref={textarea} value={question} onChange={(event) => setQuestion(event.target.value)} onKeyDown={onQuestionKeyDown} placeholder={documents.length ? 'Ask anything about your documents…' : 'Add a PDF to start asking questions…'} aria-label="Your question" rows={1} disabled={loading} /><div className="composer-footer"><div className="composer-controls"><button type="button" className="attach-button button-secondary" aria-label="Attach documents" title="Attach documents" onClick={() => document.getElementById('document-library')?.classList.add('library-open')}><Icon name="plus" size={16} /><span>Attach</span></button><button type="button" className="data-source button-secondary" aria-label={`Data source, ${selectedDocs.length} selected ${selectedDocs.length === 1 ? 'document' : 'documents'}`} onClick={() => document.getElementById('document-library')?.classList.add('library-open')}><Icon name="file" size={13} /> Data source <span className="count-badge">{selectedDocs.length}</span></button></div><div className="composer-submit"><span className="composer-grounding">{selectedDocs.length ? `Searching ${selectedDocs.length} selected ${selectedDocs.length === 1 ? 'document' : 'documents'}` : 'Answers are grounded in your sources'}</span><button className="send-button button-primary" type="submit" disabled={!question.trim() || loading || documents.length === 0} aria-label="Send question"><Icon name="send" size={18} /></button></div></div></form><div className="composer-note">AI can make mistakes. Verify important details in the original source.</div></div>
          </div>
        <aside id="document-library" className="library-panel" aria-label="Document library"><div className="library-head"><div className="library-title"><div className="library-kicker">REFERENCE LIBRARY</div><h2>Your documents <span className="count-badge" aria-label={`${documents.length} documents`}>{documents.length}</span></h2></div><button className="add-document button-icon" onClick={() => fileInput.current?.click()} aria-label="Add Documents" title="Add Documents"><Icon name="plus" size={17} /></button><input ref={fileInput} type="file" accept="application/pdf,.pdf" multiple hidden onChange={onFileChange} /><button className="library-close button-icon" onClick={() => document.getElementById('document-library')?.classList.remove('library-open')} aria-label="Close document library"><Icon name="close" /></button></div>
          <p className="library-intro">Choose which sources DocuQuery can reference in this conversation.</p>
          <div className={`upload-zone ${documents.length ? 'upload-zone-compact' : ''}`} role="button" aria-label="Add Documents" title="Add Documents" tabIndex={0} onClick={() => fileInput.current?.click()} onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') fileInput.current?.click() }}><div className="upload-icon"><Icon name="upload" size={19} /></div><strong>Add Documents</strong><span>Drop files here or <b>browse</b></span><small>PDF · up to 25 MiB each</small></div>
          {uploading && <div className="upload-progress"><div><span>Uploading and indexing</span><span>{uploadProgress}%</span></div><div className="progress-track"><i style={{ width: `${uploadProgress}%` }} /></div><small>Large documents can take a moment to process.</small></div>}
          {uploadResults.length > 0 && <div className="upload-results" role="status">{uploadResults.map((result, index) => <div className={`upload-result ${result.status}`} key={`${result.filename}-${index}`}><span className="result-icon"><Icon name={result.status === 'indexed' ? 'check' : result.status === 'duplicate' ? 'file' : 'close'} size={14} /></span><span><strong>{result.filename}</strong><small>{result.status === 'indexed' ? 'Indexed successfully' : result.status === 'duplicate' ? 'Already in your library' : result.error ?? 'Could not index PDF'}</small></span><button className="icon-button button-icon" aria-label="Dismiss upload result" onClick={() => setUploadResults((current) => current.filter((_, itemIndex) => itemIndex !== index))}><Icon name="close" size={14} /></button></div>)}</div>}
          <div className="library-list-head"><span>INDEXED SOURCES</span><span>{documents.length}</span></div>
          <div className="document-list">{docsLoading ? <div className="library-state"><span className="mini-spinner" />Loading library</div> : documents.length === 0 ? <div className="library-empty"><div className="empty-file"><Icon name="file" size={21} /></div><strong>Your library is waiting</strong><p>Upload a PDF and its pages will be ready to search here.</p></div> : documents.map((document) => <div className="document-card" key={document.id}><label className="document-select" title={`Include ${document.filename} in answers`}><input type="checkbox" checked={selectedDocs.includes(document.id)} onChange={(event) => setSelectedDocs((current) => event.target.checked ? [...current, document.id] : current.filter((id) => id !== document.id))} /><span className="custom-check"><Icon name="check" size={12} /></span><span className="pdf-icon">PDF</span><span className="document-info"><strong title={document.filename}>{document.filename}</strong><small>{document.page_count} {document.page_count === 1 ? 'page' : 'pages'} <i /> {document.chunk_count} chunks</small></span></label><button className="icon-button button-danger document-delete" aria-label={`Delete ${document.filename}`} disabled={busyDelete === document.id} onClick={() => void removeDocument(document.id)}><Icon name="trash" size={15} /></button></div>)}</div>
          <div className="library-foot"><span className="secure-mark">⌑</span><span>Private by design<br /><small>Only you can access these sources.</small></span></div>
        </aside>
      </div>
    </main>
  </div>
}

createRoot(document.getElementById('root')!).render(<App />)


