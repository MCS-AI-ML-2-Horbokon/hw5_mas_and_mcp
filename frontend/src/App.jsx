import { useState } from 'react'
import { Link, NavLink, Route, Routes } from 'react-router-dom'
import Review from './Review.jsx'
import Chat from './Chat.jsx'
import { useApi } from './api.js'

export default function App() {
  const [version, setVersion] = useState(0)
  const chats = useApi('/api/chats', version)
  const reviews = useApi('/api/reviews', version)
  const refresh = () => setVersion((value) => value + 1)

  return (
    <div className="workspace">
      <aside className="sidebar island">
        <header>
          <Link to="/">Дослідник</Link>
          <p>Наукові статті та огляди</p>
        </header>
        <Link className="button" to="/">+ Новий чат</Link>
        <nav aria-label="Чати">
          <h2>Чати</h2>
          {chats.loading && !chats.data && <p role="status">Завантаження…</p>}
          {chats.error && <p role="alert">{chats.error}</p>}
          {chats.data?.length === 0 && <p>Ще немає розмов</p>}
          {chats.data?.map((chat) => (
            <NavLink key={chat.thread_id} to={`/chats/${chat.thread_id}`}>
              {chat.title}
            </NavLink>
          ))}
        </nav>
        <nav aria-label="Публікації">
          <h2>Публікації</h2>
          {reviews.loading && !reviews.data && <p role="status">Завантаження…</p>}
          {reviews.error && <p role="alert">{reviews.error}</p>}
          {reviews.data?.length === 0 && <p>Публікацій поки немає</p>}
          {reviews.data?.map((review) => (
            <NavLink key={review.review_id} to={`/reviews/${review.review_id}`}>
              {review.title}
            </NavLink>
          ))}
        </nav>
      </aside>
      <main className="content island">
        <Routes>
          <Route path="/" element={<Chat onChange={refresh} />} />
          <Route path="/chats/:threadId" element={<Chat onChange={refresh} />} />
          <Route path="/reviews/:reviewId" element={<Review />} />
          <Route path="/drafts/:reviewId" element={<Review draft />} />
          <Route path="*" element={<h1>Сторінку не знайдено</h1>} />
        </Routes>
      </main>
    </div>
  )
}
