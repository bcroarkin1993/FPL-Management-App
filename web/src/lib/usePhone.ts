import { useEffect, useState } from "react";

/** Tailwind's `md` breakpoint: below it is the phone layout
 *  (docs/design/mobile.md). For the few things CSS cannot reach, such as a
 *  Plotly layout. Prefer `max-md:` classes everywhere else. */
export const PHONE_QUERY = "(max-width: 767px)";

export function usePhone(): boolean {
  const [phone, setPhone] = useState(() => typeof window !== "undefined" && window.matchMedia(PHONE_QUERY).matches);
  useEffect(() => {
    const mq = window.matchMedia(PHONE_QUERY);
    const on = () => setPhone(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return phone;
}
