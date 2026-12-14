import {
  Link,
  Outlet,
  createHashHistory,
  createRootRoute,
  createRoute,
  createRouter,
} from "@tanstack/react-router";
import { AnalyzePage } from "./routes/AnalyzePage";
import { GalleryPage } from "./routes/GalleryPage";
import { EvaluationPage } from "./routes/EvaluationPage";
import { ModelStamp } from "./components/ModelStamp";

/*
  Rute dibuat dengan kode, bukan lewat plugin file-based: tiga halaman tidak
  sepadan dengan biaya codegen, dan build tanpa plugin berarti tidak ada langkah
  generasi yang bisa gagal di mesin presentasi.
*/

function Shell() {
  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <strong>Alumada</strong>
          <span>action recognition</span>
        </div>
        <nav className="nav">
          <Link to="/" activeOptions={{ exact: true }}>
            Analisis
          </Link>
          <Link to="/gallery">Galeri</Link>
          <Link to="/evaluate">Evaluasi</Link>
        </nav>
        <div className="spacer" />
        <ModelStamp />
      </header>
      <Outlet />
    </div>
  );
}

const rootRoute = createRootRoute({ component: Shell });

const analyzeRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/",
  component: AnalyzePage,
});

const galleryRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/gallery",
  component: GalleryPage,
});

const evaluationRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/evaluate",
  component: EvaluationPage,
});

const routeTree = rootRoute.addChildren([analyzeRoute, galleryRoute, evaluationRoute]);

export const router = createRouter({
  routeTree,
  history: createHashHistory(),
  defaultPreload: "intent",
  scrollRestoration: true,
});

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
