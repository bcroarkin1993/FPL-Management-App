import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router";
import { DASHBOARD, SETTINGS_NAV, counterpart, formatOf, navFor, type Format, type NavItem } from "../lib/pages";

const STORE = "fpl.sidebar.format";

function Item({ i }: { i: NavItem }) {
  return (
    <NavLink to={i.path} end
      className={({ isActive }) => `flex items-center gap-2 rounded-md px-2 py-1 ${isActive ? "bg-panel font-semibold text-accent" : "text-text/90 hover:bg-panel/60"}`}>
      <span className="w-5 text-center">{i.icon}</span>{i.label}
    </NavLink>
  );
}

/** One format's pages at a time, grouped by job; shared pages in every view;
 *  settings pinned at the bottom. The format follows the URL (a link to a
 *  Classic page shows the Classic sidebar) and is remembered otherwise. */
export default function Layout() {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const [format, setFormat] = useState<Format>(() => formatOf(location.pathname) ?? ((localStorage.getItem(STORE) as Format) || "draft"));
  useEffect(() => { const f = formatOf(pathname); if (f && f !== format) setFormat(f); }, [pathname]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => localStorage.setItem(STORE, format), [format]);
  const choose = (f: Format) => { setFormat(f); if (formatOf(pathname)) navigate(counterpart(pathname, f)); };

  return (
    <div className="flex min-h-full">
      <aside className="sticky top-0 flex h-screen w-60 shrink-0 flex-col border-r border-border bg-[#262730]/40 text-sm print:hidden">
        <div className="px-3 pb-2 pt-4">
          <div className="mb-3 px-2 text-base font-bold text-accent">FPL Management</div>
          <Item i={DASHBOARD} />
          <div className="mt-3 grid grid-cols-2 rounded-lg border border-border p-0.5 text-xs font-semibold" role="tablist" aria-label="Format">
            {(["draft", "classic"] as const).map((f) => (
              <button key={f} role="tab" aria-selected={format === f} onClick={() => choose(f)}
                className={`rounded-md py-1.5 ${format === f ? "bg-accent/15 text-accent" : "text-muted hover:text-text"}`}>
                {f === "draft" ? "📋 Draft" : "🏆 Classic"}
              </button>
            ))}
          </div>
        </div>
        <nav className="min-h-0 flex-1 overflow-y-auto px-3 pb-3">
          {navFor(format).map((g) => (
            <div key={g.label} className="mt-3">
              <div className="eyebrow px-2 pb-0.5">{g.label}</div>
              {g.items.map((i) => <Item key={i.path} i={i} />)}
            </div>
          ))}
        </nav>
        <div className="border-t border-border px-3 py-2">
          {SETTINGS_NAV.map((i) => <Item key={i.path} i={i} />)}
        </div>
      </aside>
      <main className="min-w-0 flex-1 px-8 py-6">
        <Outlet />
      </main>
    </div>
  );
}
