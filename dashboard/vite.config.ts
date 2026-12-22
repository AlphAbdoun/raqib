import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const api = process.env.RAQIB_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": { target: api, rewrite: (path) => path.replace(/^\/api/, "") } } },
  preview: { proxy: { "/api": { target: api, rewrite: (path) => path.replace(/^\/api/, "") } } },
  test: { environment: "node", include: ["src/**/*.test.ts"] },
});
