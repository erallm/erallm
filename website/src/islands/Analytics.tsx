import { useEffect } from "react";
import { analytics } from "../lib/analytics";

/** Renders nothing. Starts PostHog (pageview, pageleave, autocapture) once the page loads. */
export default function Analytics() {
  useEffect(() => {
    void analytics();
  }, []);
  return null;
}
