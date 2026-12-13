import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '')
  const backend = env.VITE_BACKEND_URL || 'http://127.0.0.1:8000'
  return {
    base: '/DocuQuery/',
    plugins: [react()],
    server: {
      port: 5173,
      proxy: {
        '/documents': backend,
        '/chat': backend,
        '/health': backend,
      },
    },
  }
})
