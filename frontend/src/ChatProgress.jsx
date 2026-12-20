export default function ChatProgress({ events, working }) {
  const lastEvent = events.at(-1)
  let status = 'Агент починає дослідження…'
  if (lastEvent) {
    status = `${lastEvent.agent}: ${lastEvent.activity}`
  }

  return (
    <>
      {working && <p role="status">{status}</p>}
      {events.length > 0 && (
        <details className="progress">
          <summary>Етапи дослідження ({events.length})</summary>
          <ol>
            {events.map((event) => (
              <li key={event.id}>
                <strong>{event.agent}:</strong> {event.activity}
              </li>
            ))}
          </ol>
        </details>
      )}
    </>
  )
}
