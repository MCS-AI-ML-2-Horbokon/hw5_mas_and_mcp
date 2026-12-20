import { useEffect, useState } from 'react'

export async function request(path, options) {
  const response = await fetch(path, options)
  const result = await response.json()
  if (!response.ok) {
    const hasMessage = typeof result.detail === 'string'
    const message = hasMessage ? result.detail : 'Не вдалося виконати запит.'
    throw new Error(message)
  }
  return result
}

export function useApi(path, version = 0) {
  const [state, setState] = useState({ path, loading: true })

  useEffect(() => {
    if (!path) {
      setState({ path, data: null })
      return
    }
    const controller = new AbortController()
    setState((previous) => {
      if (previous.path === path) {
        return { ...previous, loading: true }
      }
      return { path, loading: true }
    })

    async function load() {
      try {
        const data = await request(path, { signal: controller.signal })
        if (!controller.signal.aborted) {
          setState({ path, data })
        }
      } catch (error) {
        if (!controller.signal.aborted) {
          setState({ path, error: error.message })
        }
      }
    }

    load()
    return () => controller.abort()
  }, [path, version])

  if (state.path !== path) return { loading: true }
  return state
}
