import { useEffect, useState } from "react";
import { OfflineBanner } from "./offline";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router";
import { ArrowLeftRight, BarChart3, CalendarDays, House, Menu, X, type LucideIcon } from "lucide-react";
import { DASHBOARD, SETTINGS_NAV, counterpart, formatOf, navFor, pageTitle, type Format, type NavItem } from "../lib/pages";

const STORE = "fpl.sidebar.format";

function Item({ i }: { i: NavItem }) {
  return (
    <NavLink to={i.path} end
      className={({ isActive }) => `flex items-center gap-2 rounded-md px-2 py-1 max-md:py-2.5 ${isActive ? "bg-panel font-semibold text-accent" : "text-text/90 hover:bg-panel/60"}`}>
      <span className="w-5 text-center">{i.icon}</span>{i.label}
    </NavLink>
  );
}

/** The sidebar's contents, shared by the laptop sidebar and the phone drawer,
 *  so the two can never list different pages. */
function NavPanel({ format, choose }: { format: Format; choose: (f: Format) => void }) {
  return (
    <>
      <div className="px-3 pb-2 pt-4">
        <div className="mb-3 px-2 text-base font-bold text-accent">FPL Management</div>
        <Item i={DASHBOARD} />
        <div className="mt-3 grid grid-cols-2 rounded-lg border border-border p-0.5 text-xs font-semibold max-md:text-sm" role="tablist" aria-label="Format">
          {(["draft", "classic"] as const).map((f) => (
            <button key={f} role="tab" aria-selected={format === f} onClick={() => choose(f)}
              className={`rounded-md py-1.5 max-md:py-2.5 ${format === f ? "bg-accent/15 text-accent" : "text-muted hover:text-text"}`}>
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
    </>
  );
}

interface Tab { label: string; icon: LucideIcon; path: string }

/** The phone's bottom tabs: the pages used most on a phone, in the current
 *  format. Everything else is in the Menu drawer. */
export function phoneTabs(format: Format): Tab[] {
  return [
    { label: "Home", icon: House, path: `/${format}` },
    { label: "Hub", icon: BarChart3, path: "/projections" },
    { label: "Fixtures", icon: CalendarDays, path: `/${format}/fixtures` },
    format === "draft"
      ? { label: "Waivers", icon: ArrowLeftRight, path: "/draft/waivers" }
      : { label: "Transfers", icon: ArrowLeftRight, path: "/classic/transfers" },
  ];
}

/** One format's pages at a time, grouped by job; shared pages in every view;
 *  settings pinned at the bottom. The format follows the URL (a link to a
 *  Classic page shows the Classic sidebar) and is remembered otherwise.
 *
 *  Laid out by screen width, not by device (Tailwind's `md`, 768px): below it
 *  the sidebar becomes a top bar + drawer and a bottom tab bar
 *  (docs/design/mobile.md). */
export default function Layout() {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const [format, setFormat] = useState<Format>(() => formatOf(location.pathname) ?? ((localStorage.getItem(STORE) as Format) || "draft"));
  const [drawer, setDrawer] = useState(false);
  useEffect(() => { const f = formatOf(pathname); if (f && f !== format) setFormat(f); }, [pathname]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => localStorage.setItem(STORE, format), [format]);
  useEffect(() => setDrawer(false), [pathname]);
  useEffect(() => {
    if (!drawer) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setDrawer(false);
    window.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => { window.removeEventListener("keydown", onKey); document.body.style.overflow = ""; };
  }, [drawer]);
  const choose = (f: Format) => { setFormat(f); if (formatOf(pathname)) navigate(counterpart(pathname, f)); };
  const title = pageTitle(pathname);

  return (
    <div className="flex min-h-full">
      {/* Laptop: the sidebar. */}
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-border bg-[#262730]/40 text-sm md:flex print:hidden">
        <NavPanel format={format} choose={choose} />
      </aside>

      {/* Phone: top bar. */}
      <header className="safe-top fixed inset-x-0 top-0 z-30 border-b border-border bg-ground/95 backdrop-blur md:hidden print:hidden" data-testid="phone-topbar">
        <div className="flex h-12 items-center gap-2 px-2">
          <button onClick={() => setDrawer(true)} aria-label="Open menu" className="grid h-11 w-11 place-items-center rounded-md text-text">
            <Menu size={22} />
          </button>
          <div className="min-w-0 flex-1 truncate font-display text-base font-bold">{title}</div>
          <span className="pr-2 text-xs font-semibold text-muted">{format === "draft" ? "Draft" : "Classic"}</span>
        </div>
      </header>

      {/* Phone: the menu drawer. */}
      <div className={`fixed inset-0 z-40 md:hidden ${drawer ? "" : "pointer-events-none"}`} aria-hidden={!drawer}>
        <div onClick={() => setDrawer(false)}
          className={`absolute inset-0 bg-black/60 transition-opacity motion-reduce:transition-none ${drawer ? "opacity-100" : "opacity-0"}`} />
        <aside role="dialog" aria-label="Menu" data-testid="phone-drawer"
          className={`safe-top safe-bottom absolute inset-y-0 left-0 flex w-[min(20rem,85vw)] flex-col border-r border-border bg-ground text-[15px] transition-transform motion-reduce:transition-none ${drawer ? "translate-x-0" : "-translate-x-full"}`}>
          <button onClick={() => setDrawer(false)} aria-label="Close menu" className="absolute right-2 top-[calc(env(safe-area-inset-top)+0.5rem)] grid h-11 w-11 place-items-center rounded-md text-muted">
            <X size={20} />
          </button>
          {drawer && <NavPanel format={format} choose={choose} />}
        </aside>
      </div>

      <main className="min-w-0 flex-1 px-3 pb-[calc(4.5rem+env(safe-area-inset-bottom))] pt-[calc(3.75rem+env(safe-area-inset-top))] md:px-8 md:py-6">
        <OfflineBanner />
        <Outlet />
      </main>

      {/* Phone: bottom tabs. */}
      <nav aria-label="Main" data-testid="phone-tabs"
        className="safe-bottom fixed inset-x-0 bottom-0 z-30 grid grid-cols-5 border-t border-border bg-ground/95 backdrop-blur md:hidden print:hidden">
        {phoneTabs(format).map((t) => (
          <NavLink key={t.path} to={t.path} end
            className={({ isActive }) => `flex h-14 flex-col items-center justify-center gap-0.5 text-[11px] font-medium ${isActive ? "text-accent" : "text-muted"}`}>
            <t.icon size={21} strokeWidth={1.8} />{t.label}
          </NavLink>
        ))}
        <button onClick={() => setDrawer(true)} className="flex h-14 flex-col items-center justify-center gap-0.5 text-[11px] font-medium text-muted">
          <Menu size={21} strokeWidth={1.8} />Menu
        </button>
      </nav>
    </div>
  );
}
