import { useEffect, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { request, useApi } from './api.js'
import ChatMessage from './ChatMessage.jsx'
import ChatProgress from './ChatProgress.jsx'
import DraftApproval from './DraftApproval.jsx'

export default function Chat({ onChange }) {
  const { threadId } = useParams()
  const navigate = useNavigate()
  const [version, setVersion] = useState(0)
  const historyPath = threadId ? `/api/chats/${threadId}` : null
  const { data, loading, error: loadError } = useApi(historyPath, version)
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [error, setError] = useState('')
  const history = useRef(null)
  const messages = data?.messages || []
  const events = data?.events || []
  const draft = data?.draft
  const initialLoading = loading && !data && !!threadId
  const working = busy || data?.busy || initialLoading
  const errorMessage = error || loadError || data?.error
  const inputDisabled = working || deleting || !!loadError
  const sendDisabled = inputDisabled || !text.trim()
  const messageLabel = draft ? 'Запропонуйте зміни або продовжте розмову' : 'Повідомлення'

  useEffect(() => {
    setText('')
    setError('')
    document.title = 'Чат — Дослідник'
  }, [threadId])

  useEffect(() => {
    if (history.current) {
      history.current.scrollTop = history.current.scrollHeight
    }
  }, [messages.length])

  useEffect(() => {
    if (!threadId) return
    const timer = setInterval(() => setVersion((value) => value + 1), 1500)
    return () => clearInterval(timer)
  }, [threadId])

  async function send(approval = null) {
    const message = text.trim()
    if (working || deleting || (!approval && !message)) return
    setBusy(true)
    setError('')
    try {
      let targetId = threadId
      if (!targetId) {
        const newChat = { title: message.slice(0, 100) }
        const created = await request('/api/chats', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(newChat),
        })
        targetId = created.thread_id
        navigate(`/chats/${targetId}`)
        onChange()
      }

      const payload = { thread_id: targetId }
      if (approval) {
        payload.approval = approval
      } else {
        payload.message = message
      }
      const result = await request('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      setText('')
      setVersion((value) => value + 1)
      onChange()
      navigate(`/chats/${result.thread_id}`)
    } catch (error) {
      setError(error.message)
    } finally {
      setBusy(false)
    }
  }

  function handleSubmit(event) {
    event.preventDefault()
    send()
  }

  async function deleteChat() {
    if (working || deleting || !threadId) return
    if (!window.confirm('Видалити чат і його історію?')) return

    setDeleting(true)
    setError('')
    try {
      await request(`/api/chats/${threadId}`, { method: 'DELETE' })
      onChange()
      navigate('/')
    } catch (error) {
      setError(error.message)
    } finally {
      setDeleting(false)
    }
  }

  return (
    <section className="chat" aria-labelledby="chat-title">
      <header>
        <p className="eyebrow">ДОСЛІДНИЦЬКИЙ АГЕНТ</p>
        <h1 id="chat-title">{data?.title || 'Нова розмова'}</h1>
      </header>
      <div className="chat-history" role="log" aria-label="Історія чату" ref={history}>
        {initialLoading && <p role="status">Завантажуємо розмову…</p>}
        {!threadId && (
          <div className="empty">
            <h2>Що дослідимо сьогодні?</h2>
            <p>Поставте питання про статтю або попросіть підготувати рев’ю.</p>
          </div>
        )}
        {messages.map((message, index) => (
          <ChatMessage key={index} message={message} />
        ))}
      </div>
      <ChatProgress events={events} working={working} />
      {errorMessage && <p role="alert">{errorMessage}</p>}
      <DraftApproval draft={draft} disabled={working || deleting} onDecision={send} />
      <form className="composer" onSubmit={handleSubmit}>
        <label htmlFor="chat-message">{messageLabel}</label>
        <textarea
          id="chat-message"
          placeholder="Запитайте про дослідження…"
          value={text}
          onChange={(event) => setText(event.target.value)}
          rows={3}
          maxLength={100000}
          disabled={inputDisabled}
          required
        />
        <div className="composer-actions">
          <button disabled={sendDisabled}>Надіслати</button>
          {threadId && (
            <button
              type="button"
              className="secondary"
              disabled={working || deleting || !data}
              onClick={deleteChat}
            >
              {deleting ? 'Видалення…' : 'Видалити чат'}
            </button>
          )}
        </div>
      </form>
    </section>
  )
}
