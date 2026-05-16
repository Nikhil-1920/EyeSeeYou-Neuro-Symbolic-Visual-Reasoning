import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/predict':       'http://localhost:8081',
      '/query':         'http://localhost:8081',
      '/explain':       'http://localhost:8081',
      '/history':       'http://localhost:8081',
      '/clear_history': 'http://localhost:8081',
      '/health':        'http://localhost:8081',
    },
  },
})
