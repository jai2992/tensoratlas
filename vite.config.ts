import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: { input: ['index.html', 'learn/convolution/index.html', 'learn/onnx-graph-viewer/index.html', 'learn/convolution-types/index.html'] },
  },
});
