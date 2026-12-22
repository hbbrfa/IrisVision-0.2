import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// /api dan /health diteruskan ke backend FastAPI (lokal: http://localhost:8000; docker: http://api:8000)
const target = process.env.VITE_API_TARGET || 'http://localhost:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    proxy: {
      '/api': { target, changeOrigin: true },
      '/health': { target, changeOrigin: true },
    },
  },
})
