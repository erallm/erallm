// PostHog product analytics, loaded lazily and only when a project key is baked in at build time.
// Privacy: cookieless mode (no cookies, no localStorage; PostHog hashes visitors server-side), no session
// replay, no surveys, no external scripts, Do Not Track respected. Requests go to the same-origin /relay
// proxy (functions/relay), so the CSP stays 'self' only.
//
// Build-time env (set in CI from repository variables; unset locally, which disables analytics):
//   VITE_POSTHOG_KEY     project API key (phc_..., public by design)
//   VITE_POSTHOG_REGION  "us" (default) or "eu"; must match functions/relay POSTHOG_REGION
import type { PostHog } from "posthog-js";

const KEY = import.meta.env.VITE_POSTHOG_KEY as string | undefined;
const REGION = (import.meta.env.VITE_POSTHOG_REGION as string | undefined) === "eu" ? "eu" : "us";

let ready: Promise<PostHog | null> | null = null;

export function analytics(): Promise<PostHog | null> {
  if (!ready) ready = init();
  return ready;
}

async function init(): Promise<PostHog | null> {
  if (!KEY || typeof window === "undefined") return null;
  const { default: posthog } = await import("posthog-js");
  posthog.init(KEY, {
    api_host: `${window.location.origin}/relay`,
    ui_host: `https://${REGION}.posthog.com`,
    cookieless_mode: "always",
    respect_dnt: true,
    capture_pageview: true,
    capture_pageleave: true,
    autocapture: true,
    disable_session_recording: true,
    disable_surveys: true,
    disable_product_tours: true,
    disable_conversations: true,
    disable_external_dependency_loading: true,
  });
  return posthog;
}

export type EventName =
  | "fit_checked"
  | "wish_submitted"
  | "pareto_point_pinned"
  | "pareto_metric_changed"
  | "code_copied"
  | "outbound_click";

/** Fire-and-forget event. Resolves to false when analytics is disabled in this build. */
export async function track(event: EventName, props: Record<string, string | number | boolean>, instant = false): Promise<boolean> {
  const ph = await analytics();
  if (!ph) return false;
  ph.capture(event, props, instant ? { send_instantly: true } : undefined);
  return true;
}

export const analyticsEnabled = Boolean(KEY);
