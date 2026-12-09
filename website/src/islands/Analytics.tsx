import { useEffect } from "react";
import { analytics, track } from "../lib/analytics";

function destOf(host: string): string {
  if (host === "github.com" || host.endsWith(".github.com")) return "github";
  if (host === "huggingface.co" || host.endsWith(".huggingface.co")) return "huggingface";
  return host;
}

function placementOf(link: Element): string {
  const section = link.closest("section[id]");
  if (section) return section.id;
  if (link.closest("header")) return "header";
  if (link.closest("footer")) return "footer";
  return "other";
}

function onClick(event: MouseEvent) {
  const link = event.target instanceof Element ? event.target.closest("a[href]") : null;
  if (!(link instanceof HTMLAnchorElement)) return;
  let url: URL;
  try {
    url = new URL(link.href, window.location.href);
  } catch {
    return;
  }
  if (!url.protocol.startsWith("http") || url.origin === window.location.origin) return;
  void track("outbound_click", { dest: destOf(url.hostname), host: url.hostname, path: url.pathname, placement: placementOf(link) }, true);
}

/** Renders nothing. Starts PostHog (pageview, pageleave, autocapture) once the page loads and tracks outbound link clicks. */
export default function Analytics() {
  useEffect(() => {
    void analytics();
    document.addEventListener("click", onClick, { capture: true });
    return () => document.removeEventListener("click", onClick, { capture: true });
  }, []);
  return null;
}
