import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { request, useApi } from './api.js'

export default function Chat({ onChange }) {
  const { threadId } = useParams()
  const navigate = useNavigate()
  const [version, setVersion] = useState(0)
  const { data, loading, error: loadError } = useApi(threadId ? `/api/chats/${threadId}` : null, version)
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const history = useRef(null)
  const messages = data?.messages || []
  const draft = data?.draft
  const working = busy || data?.busy || (loading && !data && !!threadId)

  useEffect(() => {
    setText('')
    setError('')
    document.title = 'Чат — Дослідник'
  }, [threadId])

  useEffect(() => {
    if (history.current) history.current.scrollTop = history.current.scrollHeight
  }, [data?.messages?.length])

  useEffect(() => {
    if (!threadId) return
    const timer = setInterval(() => setVersion((value) => value + 1), 1500)
    return () => clearInterval(timer)
  }, [threadId])

  async function send(approval = null) {
    const message = text.trim()
    if (working || (!approval && !message)) return
    setBusy(true)
    setError('')
    try {
      let targetId = threadId
      if (!targetId) {
        const created = await request('/api/chats', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title: message.slice(0, 100) }),
        })
        targetId = created.thread_id
        navigate(`/chats/${targetId}`)
        onChange()
      }
      const result = await request('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ thread_id: targetId, ...(approval ? { approval } : { message }) }),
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

  return (
    <section className="chat" aria-labelledby="chat-title">
      <header><p className="eyebrow">ДОСЛІДНИЦЬКИЙ АГЕНТ</p><h1 id="chat-title">{data?.title || 'Нова розмова'}</h1></header>
      <div className="chat-history" role="log" aria-label="Історія чату" ref={history}>
        {loading && !data && threadId && <p role="status">Завантажуємо розмову…</p>}
        {!threadId && <div className="empty"><h2>Що дослідимо сьогодні?</h2><p>Поставте питання про статтю або попросіть підготувати рев’ю.</p></div>}
        {messages.map((message, index) => <div className={`message ${message.role}`} key={index}>
          <strong>{message.role === 'user' ? 'Ви' : 'Дослідник'}</strong>
          {message.role === 'assistant'
            ? <div className="markdown" dangerouslySetInnerHTML={{ __html: message.html }} />
            : <p>{message.content}</p>}
          {message.draft_url && <Link to={new URL(message.draft_url, window.location.origin).pathname}>Відкрити чернетку →</Link>}
          {message.url && <Link to={new URL(message.url, window.location.origin).pathname}>Відкрити опублікований огляд →</Link>}
        </div>)}
      </div>
      {working && <p role="status">{data?.events?.length
        ? `${data.events.at(-1).agent}: ${data.events.at(-1).activity}`
        : 'Агент починає дослідження…'}</p>}
      {data?.events?.length > 0 && <details className="progress">
        <summary>Етапи дослідження ({data.events.length})</summary>
        <ol>{data.events.map((event) => <li key={event.id}><strong>{event.agent}:</strong> {event.activity}</li>)}</ol>
      </details>}
      {(error || loadError || data?.error) && <p role="alert">{error || loadError || data.error}</p>}
      {draft && <div className="approval">
        <p><Link to={new URL(draft.url, window.location.origin).pathname}>Чернетка: {draft.title}</Link></p>
        <button disabled={working} onClick={() => send({ action: 'approve' })}>Опублікувати</button>{' '}
        <button className="secondary" disabled={working} onClick={() => send({ action: 'reject' })}>Відхилити</button>
      </div>}
      <form className="composer" onSubmit={(event) => { event.preventDefault(); send() }}>
        <label htmlFor="chat-message">{draft ? 'Запропонуйте зміни або продовжте розмову' : 'Повідомлення'}</label>
        <textarea id="chat-message" placeholder="Запитайте про дослідження…" value={text} onChange={(event) => setText(event.target.value)} rows={3} maxLength={100000} disabled={working || !!loadError} required />
        <button disabled={working || !!loadError || !text.trim()}>Надіслати</button>
      </form>
    </section>
  )
}
