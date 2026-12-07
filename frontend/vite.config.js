
import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const frontendDirectory = dirname(fileURLToPath(import.meta.url))
const projectRoot = resolve(frontendDirectory, '..')

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, projectRoot, '')
  const toolApiKey = env.TOOL_API_KEY || process.env.TOOL_API_KEY

  if (!toolApiKey) {
    console.warn(
      'TOOL_API_KEY was not found. Protected API requests may fail.'
    )
  }

  return {
    plugins: [react()],

    server: {
      proxy: {
        '/api/v1': {
          target: 'http://localhost:8000',
          changeOrigin: true,

          configure: (proxy) => {
            proxy.on('proxyReq', (proxyReq, req) => {
              const isProtectedEndpoint =
                req.url?.startsWith('/api/v1/history') ||
                req.url?.startsWith('/api/v1/documents') ||
                req.url?.startsWith('/api/v1/benchmark')

              if (isProtectedEndpoint && toolApiKey) {
                proxyReq.setHeader('X-API-Key', toolApiKey)
              }
            })
          },
        },
      },
    },
  }
})
