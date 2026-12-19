import { useEffect, useState } from 'react'

export async function request(path, options) {
  const response = await fetch(path, options)
  const result = await response.json()
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Не вдалося виконати запит.')
  return result
}

export function useApi(path, version = 0) {
  const [state, setState] = useState({ path, loading: true })

  useEffect(() => {
    if (!path) { setState({ path, data: null }); return }
    const controller = new AbortController()
    setState((previous) => previous.path === path ? { ...previous, loading: true } : { path, loading: true })
    request(path, { signal: controller.signal })
      .then((data) => { if (!controller.signal.aborted) setState({ path, data }) })
      .catch((error) => { if (!controller.signal.aborted) setState({ path, error: error.message }) })
    return () => controller.abort()
  }, [path, version])

  return state.path === path ? state : { loading: true }
}
