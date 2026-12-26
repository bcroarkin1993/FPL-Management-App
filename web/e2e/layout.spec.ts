import { expect, test, type Page } from "@playwright/test";
import { DASHBOARD, SETTINGS_NAV, navFor } from "../src/lib/pages";

/** Every page, at phone width (390px) and laptop width (1440px).
 *
 *  - The shell: phone gets the top bar + bottom tabs and no sidebar; laptop
 *    the reverse.
 *  - No page scrolls sideways. A wide table may scroll inside its own box;
 *    the page itself must not.
 *  - A screenshot of each, in e2e/screenshots/<project>/, to look over.
 *
 *  KNOWN_WIDE lists pages that still overflow at phone width, to be emptied
 *  page by page (plan phase 4). A listed page that has stopped overflowing
 *  fails too, so the list cannot go stale. */
const KNOWN_WIDE = new Set<string>([
  // Emptied 26 Dec 2026 (phases 2-4). Add a page here only with a reason.
]);

const ROUTES = [...new Set([
  DASHBOARD.path,
  ...navFor("draft").flatMap((g) => g.items.map((i) => i.path)),
  ...navFor("classic").flatMap((g) => g.items.map((i) => i.path)),
  ...SETTINGS_NAV.map((i) => i.path),
])];

/** Elements that run past the right edge of the screen and are not inside a
 *  box that scrolls sideways on purpose (a table). Catches both a page that
 *  scrolls sideways and content clipped by an overflow-hidden parent, which
 *  the page's scrollWidth cannot see. Returns a short label per offender. */
function outsideViewport(vw: number): string[] {
  // The device width, not innerWidth: a phone zooms out to fit an overflowing
  // page, which widens innerWidth until nothing appears to overflow.
  const scrollsX = (el: Element) => /(auto|scroll)/.test(getComputedStyle(el).overflowX);
  const out: string[] = [];
  for (const el of Array.from(document.body.querySelectorAll("*"))) {
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0 || r.right <= vw + 1) continue;
    if (el.closest("[data-testid=phone-drawer]")) continue;
    let p = el.parentElement, inScroller = false;
    while (p && p !== document.body) { if (scrollsX(p)) { inScroller = true; break; } p = p.parentElement; }
    if (inScroller) continue;
    // Report the outermost offender only: its children follow it out.
    const parent = el.parentElement;
    if (parent && parent.getBoundingClientRect().right > vw + 1 && parent !== document.body && !scrollsX(parent)) continue;
    const text = (el.textContent ?? "").trim().replace(/\s+/g, " ").slice(0, 40);
    out.push(`<${el.tagName.toLowerCase()}> +${Math.round(r.right - vw)}px "${text}"`);
  }
  return out.slice(0, 8);
}

async function settle(page: Page) {
  // Pages fetch one query per section; wait until no section is still loading.
  await page.waitForLoadState("networkidle", { timeout: 60_000 }).catch(() => {});
  await expect(page.locator(".animate-pulse")).toHaveCount(0, { timeout: 90_000 }).catch(() => {});
}

for (const route of ROUTES) {
  test(`layout ${route}`, async ({ page }, info) => {
    await page.goto(route);
    await settle(page);
    const phone = info.project.name === "phone";

    if (phone) {
      await expect(page.getByTestId("phone-topbar")).toBeVisible();
      await expect(page.getByTestId("phone-tabs")).toBeVisible();
      await expect(page.locator("aside.md\\:flex")).toBeHidden();
    } else {
      await expect(page.getByTestId("phone-tabs")).toBeHidden();
      await expect(page.locator("aside.md\\:flex")).toBeVisible();
    }

    // A table's key columns name columns it really has: a renamed column
    // would otherwise drop silently out of the phone view.
    const missing = await page.locator("[data-key-missing]").evaluateAll((els) => els.map((e) => e.getAttribute("data-key-missing")));
    expect(missing, `${route}: keyColumns names a column the table lacks`).toEqual([]);

    const slug = route.replace(/^\//, "").replace(/\//g, "_") || "root";
    await page.screenshot({ path: `e2e/screenshots/${info.project.name}/${slug}.png`, fullPage: true });

    const offenders = await page.evaluate(outsideViewport, page.viewportSize()!.width);
    const wide = offenders.length > 0;
    if (phone && KNOWN_WIDE.has(route)) {
      if (wide) console.log(`KNOWN_WIDE ${route}:\n  ${offenders.join("\n  ")}`);
      expect(wide, `${route} no longer overflows: take it off KNOWN_WIDE`).toBe(true);
    } else {
      expect(offenders, `${route} has content past the screen edge`).toEqual([]);
    }
  });
}

test("phone drawer opens, lists every page, and closes on navigation", async ({ page }, info) => {
  test.skip(info.project.name !== "phone");
  await page.goto("/draft");
  await page.getByTestId("phone-tabs").getByText("Menu").click();
  const drawer = page.getByTestId("phone-drawer");
  await expect(drawer.getByRole("link", { name: /Waiver Wire/ })).toBeVisible();
  await drawer.getByRole("link", { name: /Projected Lineups/ }).click();
  await expect(page).toHaveURL(/\/fpl\/lineups$/);
  await expect(drawer.getByRole("link", { name: /Waiver Wire/ })).toHaveCount(0);
  await expect(page.getByTestId("phone-topbar")).toContainText("Projected Lineups");
});

test("phone tabs follow the format", async ({ page }, info) => {
  test.skip(info.project.name !== "phone");
  await page.goto("/classic");
  const tabs = page.getByTestId("phone-tabs");
  await expect(tabs.getByRole("link", { name: "Transfers" })).toHaveAttribute("href", "/classic/transfers");
  await expect(tabs.getByRole("link", { name: "Fixtures" })).toHaveAttribute("href", "/classic/fixtures");
  await page.goto("/draft");
  await expect(tabs.getByRole("link", { name: "Waivers" })).toHaveAttribute("href", "/draft/waivers");
});

test("home-screen app manifest and icons are served", async ({ request }) => {
  const m = await (await request.get("/manifest.json")).json();
  expect(m.display).toBe("standalone");
  for (const i of m.icons) expect((await request.get(i.src)).status()).toBe(200);
  expect((await request.get("/apple-touch-icon.png")).status()).toBe(200);
});

test("phone tables show key columns until All columns is tapped", async ({ page }, info) => {
  test.skip(info.project.name !== "phone");
  await page.goto("/projections");
  await settle(page);
  const bar = page.getByTestId("table-columns").first();
  const table = page.locator("main table").first();
  const heads = () => table.locator("thead th").count();
  await expect(bar).toContainText(/\d+ of \d+ columns/);
  const few = await heads();
  await bar.getByRole("button", { name: "All columns" }).click();
  expect(await heads()).toBeGreaterThan(few);
  await bar.getByRole("button", { name: "Key columns" }).click();
  expect(await heads()).toBe(few);
});

test("laptop tables show every column, with no toggle", async ({ page }, info) => {
  test.skip(info.project.name !== "laptop");
  await page.goto("/projections");
  await settle(page);
  await expect(page.locator("main table").first()).toBeVisible();
  await expect(page.getByTestId("table-columns")).toHaveCount(0);
});
