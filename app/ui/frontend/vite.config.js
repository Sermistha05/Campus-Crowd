import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  base: './', // Essential for Streamlit custom component iframe relative paths
  server: {
    port: 5173,
    cors: true,
  },
  build: {
    outDir: 'dist',
    assetsDir: 'assets',
  },
});

