import { NavLink, Outlet } from "react-router";
import { ExternalLink } from "lucide-react";
import { LEGACY_URL, SECTIONS } from "../lib/pages";

/** The sidebar mirrors the legacy app's three sections. Unported pages open
 *  the legacy app, marked as such, so nothing is unreachable mid-migration. */
export default function Layout() {
  return (
    <div className="flex min-h-full">
      <aside className="w-60 shrink-0 print:hidden border-r border-border bg-[#262730]/40 px-3 py-5 text-sm">
        <div className="mb-5 px-2 text-base font-bold text-accent">FPL Management</div>
        {SECTIONS.map((s) => (
          <div key={s.key} className="mb-4">
            <div className="eyebrow px-2">{s.label}</div>
            {s.pages.map((p) =>
              p.path ? (
                <NavLink
                  key={p.label}
                  to={p.path}
                  end
                  className={({ isActive }) =>
                    `block rounded-md px-2 py-1.5 ${isActive ? "bg-panel text-accent" : "hover:bg-panel/60"}`
                  }
                >
                  {p.icon} {p.label}
                </NavLink>
              ) : (
                <a
                  key={p.label}
                  href={LEGACY_URL}
                  target="_blank"
                  rel="noreferrer"
                  title="Not ported yet: opens the legacy Streamlit app"
                  className="flex items-center justify-between rounded-md px-2 py-1.5 text-dim hover:bg-panel/60 hover:text-muted"
                >
                  <span>
                    {p.icon} {p.label}
                  </span>
                  <ExternalLink size={12} />
                </a>
              ),
            )}
          </div>
        ))}
      </aside>
      <main className="min-w-0 flex-1 px-8 py-6">
        <Outlet />
      </main>
    </div>
  );
}
