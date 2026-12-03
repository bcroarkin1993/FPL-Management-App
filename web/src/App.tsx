import { Navigate, Route, Routes } from "react-router";
import Layout from "./components/Layout";
import ClassicHome from "./pages/classic/Home";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Navigate to="/classic" replace />} />
        <Route path="/classic" element={<ClassicHome />} />
        <Route path="*" element={<Navigate to="/classic" replace />} />
      </Route>
    </Routes>
  );
}
