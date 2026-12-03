import { Navigate, Route, Routes } from "react-router";
import Layout from "./components/Layout";
import ClassicHome from "./pages/classic/Home";
import DraftHome from "./pages/draft/Home";
import ProjectionsHub from "./pages/projections/Hub";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Navigate to="/classic" replace />} />
        <Route path="/classic" element={<ClassicHome />} />
        <Route path="/draft" element={<DraftHome />} />
        <Route path="/projections" element={<ProjectionsHub />} />
        <Route path="*" element={<Navigate to="/classic" replace />} />
      </Route>
    </Routes>
  );
}
