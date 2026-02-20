import { defineConfig } from "vite";
import reactRefresh from "@vitejs/plugin-react-refresh";

export default defineConfig({
  plugins: [reactRefresh()],
  server: {
    port: 5173,
    proxy: {
      "/health": {
        target: "http://localhost:8080",
        changeOrigin: true
      },
      "/ingest": {
        target: "http://localhost:8080",
        changeOrigin: true
      },
      "/query": {
        target: "http://localhost:8080",
        changeOrigin: true
      }
    }
  }
});
