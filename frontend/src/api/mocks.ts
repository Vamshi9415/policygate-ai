/**
 * Mock-data fallback switch.
 *
 * The API modules used to return canned mock data whenever a request failed,
 * which made a broken or unauthenticated backend look healthy. Mock fallback
 * is now strictly opt-in and development-only: it requires the Vite dev
 * server (`import.meta.env.DEV`) AND `VITE_ENABLE_MOCKS=true`. In every other
 * case the real error is rethrown so the UI can show it.
 */
// @ts-ignore - Vite injects import.meta.env
const viteEnv = import.meta.env as { DEV?: boolean; VITE_ENABLE_MOCKS?: string }

export const MOCKS_ENABLED: boolean =
  viteEnv.DEV === true && viteEnv.VITE_ENABLE_MOCKS === 'true'
