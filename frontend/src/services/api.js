const API_BASE = import.meta.env.VITE_API_URL || '/api/v1'

let authToken = localStorage.getItem('gp_token') || ''

export function setToken(token) {
  authToken = token || ''
}

function apiUrl(path) {
  if (/^https?:\/\//i.test(path)) return path
  const base = String(API_BASE || '').replace(/\/+$/, '')
  if (path.startsWith('/')) {
    if (/^https?:\/\//i.test(base)) return `${new URL(base).origin}${path}`
    if (path === base || path.startsWith(`${base}/`) || path.startsWith(`${base}?`)) return path
  }
  return `${base}${path}`
}

function nextPage(next) {
  if (!next) return null
  try {
    const parsed = new URL(next, window.location.href)
    if (/^https?:\/\//i.test(API_BASE)) return parsed.href
    return `${parsed.pathname}${parsed.search}`
  } catch {
    return next
  }
}

function errorMessage(data, fallback) {
  if (!data || typeof data !== 'object') return fallback
  const direct = data.detail || data.error || data.message
  if (typeof direct === 'string' && direct) return direct
  if (Array.isArray(direct) && direct.length) return String(direct[0])
  for (const value of Object.values(data)) {
    if (typeof value === 'string' && value) return value
    if (Array.isArray(value) && value.length) return String(value[0])
  }
  return fallback
}

async function refreshAccess() {
  const refresh = localStorage.getItem('gp_refresh')
  if (!refresh) return null
  const res = await fetch(apiUrl('/auth/token/refresh/'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ refresh }),
  })
  if (!res.ok) {
    setToken('')
    localStorage.removeItem('gp_token')
    localStorage.removeItem('gp_refresh')
    return null
  }
  const data = await res.json()
  if (data.access) {
    localStorage.setItem('gp_token', data.access)
    setToken(data.access)
  }
  if (data.refresh) localStorage.setItem('gp_refresh', data.refresh)
  return data.access || null
}

async function request(path, options = {}, retried = false) {
  const headers = {
    'Content-Type': 'application/json',
    ...(options.headers || {}),
  }
  if (authToken) headers.Authorization = `Bearer ${authToken}`

  const res = await fetch(apiUrl(path), { ...options, headers })
  if (res.status === 401 && !retried && localStorage.getItem('gp_refresh')) {
    const next = await refreshAccess()
    if (next) return request(path, options, true)
  }
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    throw new Error(errorMessage(data, res.statusText || 'Request failed'))
  }
  return data
}

function rows(data) {
  if (Array.isArray(data)) return data
  if (data && Array.isArray(data.results)) return data.results
  return []
}

async function allRows(path) {
  const collected = []
  let next = path
  while (next) {
    const data = await request(next)
    collected.push(...rows(data))
    next = data && data.next ? nextPage(data.next) : null
  }
  return collected
}

function query(params = {}) {
  const search = new URLSearchParams()
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== '') search.append(key, value)
  })
  const text = search.toString()
  return text ? `?${text}` : ''
}

export const api = {
  health: async () => {
    const res = await fetch(apiUrl('/health/'))
    const data = await res.json().catch(() => ({}))
    if (!res.ok && res.status !== 503) {
      throw new Error(data.detail || data.error || res.statusText || 'Health check failed')
    }
    return data
  },
  predict: (body) =>
    request('/predictions/run/', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  history: (filters = {}) => allRows(`/predictions/history/${query(filters)}`),
  historyDetail: (id) => request(`/predictions/history/${id}/`),
  historyTrend: (filters = {}) => request(`/predictions/history/trend/${query(filters)}`),
  activeModel: () => request('/predictions/models/active/'),
  me: () => request('/auth/me/'),
  register: (body) =>
    request('/auth/register/', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  login: (username, password) =>
    request('/auth/token/', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }),
  listPatients: () => allRows('/patients/'),
  getPatient: (id) => request(`/patients/${id}/`),
  createPatient: (body) =>
    request('/patients/', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  updatePatient: (id, body) =>
    request(`/patients/${id}/`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),
  patientPredictions: (id) => request(`/patients/${id}/predictions/`),
  patientTrend: (id) => request(`/patients/${id}/trend/`),
}

export default api
