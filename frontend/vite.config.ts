import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

export default defineConfig(({ mode }) => {
  // Frontend-specific overrides (frontend/.env) win over the unified
  // project-root .env. Both are read Node-side only.
  const rootDir = fileURLToPath(new URL('..', import.meta.url))
  const env = { ...loadEnv(mode, rootDir, ''), ...loadEnv(mode, process.cwd(), '') }

  const backendOrigin =
    env.VITE_API_PROXY_TARGET ||
    env.FRONTEND_API_URL ||
    `http://${env.BACKEND_HOST || '127.0.0.1'}:${env.BACKEND_PORT || '8000'}`

  // The backend API key is attached by the dev-server proxy, so it never
  // enters the browser bundle. (Only VITE_-prefixed variables are exposed to
  // client code, and BACKEND_API_KEY is deliberately not one of them.)
  const apiKey = env.BACKEND_API_KEY || ''

  return {
    plugins: [react()],
    resolve: {
      alias: {
        '@': fileURLToPath(new URL('./src', import.meta.url)),
      },
    },
    server: {
      port: 5173,
      proxy: {
        '/api': {
          target: backendOrigin,
          changeOrigin: true,
          headers: apiKey ? { 'X-API-Key': apiKey } : undefined,
        },
      },
    },
  }
})
