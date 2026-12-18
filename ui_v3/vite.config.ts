import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { resolve } from 'node:path'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: '127.0.0.1',
    fs: { allow: [resolve('.'), resolve('../docs/samples_v3')] },
    proxy: { '/api/v3/': { target: 'http://127.0.0.1:8000', proxyTimeout: 10000 } },
  },
  build: { rollupOptions: { output: { manualChunks: { candles: ['lightweight-charts'] } } } },
})
