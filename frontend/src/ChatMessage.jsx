import { Link } from 'react-router-dom'

function localPath(url) {
  return new URL(url, window.location.origin).pathname
}

export default function ChatMessage({ message }) {
  const isAgent = message.role === 'assistant'
  const author = isAgent ? 'Дослідник' : 'Ви'

  return (
    <div className={`message ${message.role}`}>
      <strong>{author}</strong>
      {isAgent ? (
        <div className="markdown" dangerouslySetInnerHTML={{ __html: message.html }} />
      ) : (
        <p>{message.content}</p>
      )}
      {message.draft_url && (
        <Link to={localPath(message.draft_url)}>Відкрити чернетку →</Link>
      )}
      {message.url && (
        <Link to={localPath(message.url)}>Відкрити опублікований огляд →</Link>
      )}
    </div>
  )
}
