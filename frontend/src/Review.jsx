import { useEffect } from 'react'
import { useParams } from 'react-router-dom'
import { useApi } from './api.js'

export default function Review({ draft = false }) {
  const { reviewId } = useParams()
  const collection = draft ? 'drafts' : 'reviews'
  const { data, loading, error } = useApi(`/api/${collection}/${reviewId}`)

  useEffect(() => {
    document.title = data ? `${data.title} — Дослідник` : 'Огляд — Дослідник'
  }, [data])

  return (
    <>
      {loading && <p role="status">Завантажуємо огляд…</p>}
      {error && <p role="alert">{error}</p>}
      {data && (
        <>
          <h1>{data.title}</h1>
          {draft && (
            <p>
              <strong>Чернетка.</strong> Підтвердьте публікацію в чаті або в терміналі агента.
            </p>
          )}
          <article
            aria-label="Текст огляду"
            dangerouslySetInnerHTML={{ __html: data.html }}
          />
        </>
      )}
    </>
  )
}
