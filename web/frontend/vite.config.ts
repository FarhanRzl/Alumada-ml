import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Saat `npm run dev`, /api diteruskan ke server Go yang berjalan tanpa
// -frontend. Tanpa proxy ini, UI dev akan memanggil origin 5173 dan gagal.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8080",
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
  },
});
