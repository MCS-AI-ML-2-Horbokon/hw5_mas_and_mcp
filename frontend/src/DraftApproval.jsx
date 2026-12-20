import { Link } from 'react-router-dom'

export default function DraftApproval({ draft, disabled, onDecision }) {
  if (!draft) return null
  const draftPath = new URL(draft.url, window.location.origin).pathname

  return (
    <div className="approval">
      <p><Link to={draftPath}>Чернетка: {draft.title}</Link></p>
      <button disabled={disabled} onClick={() => onDecision({ action: 'approve' })}>
        Опублікувати
      </button>{' '}
      <button
        className="secondary"
        disabled={disabled}
        onClick={() => onDecision({ action: 'reject' })}
      >
        Відхилити
      </button>
    </div>
  )
}
