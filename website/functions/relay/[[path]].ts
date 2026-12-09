// Cloudflare Pages Function: same-origin reverse proxy for PostHog at /relay/*.
// Follows PostHog's Cloudflare proxy recipe (posthog.com/docs/advanced/proxy/cloudflare): assets go to the
// assets host and are cached, everything else goes to the ingestion host with cookies stripped and only
// PostHog Bearer keys forwarded. Set the Pages environment variable POSTHOG_REGION to "eu" for EU Cloud.

interface Env {
  POSTHOG_REGION?: string;
}

interface Ctx {
  request: Request;
  env: Env;
  waitUntil(p: Promise<unknown>): void;
}

const PREFIX = "/relay";

export async function onRequest({ request, env, waitUntil }: Ctx): Promise<Response> {
  const region = env.POSTHOG_REGION === "eu" ? "eu" : "us";
  const url = new URL(request.url);
  const path = url.pathname.startsWith(PREFIX) ? url.pathname.slice(PREFIX.length) || "/" : url.pathname;
  const target = path + url.search;

  if (path.startsWith("/static/") || path.startsWith("/array/")) {
    const cache = (caches as unknown as { default: Cache }).default;
    const hit = await cache.match(request);
    if (hit) return hit;
    const res = await fetch(`https://${region}-assets.i.posthog.com${target}`);
    waitUntil(cache.put(request, res.clone()));
    return res;
  }

  const headers = new Headers(request.headers);
  headers.delete("cookie");
  if (!/^Bearer ph[csx]_/.test(headers.get("authorization") ?? "")) headers.delete("authorization");
  headers.set("X-Forwarded-For", request.headers.get("CF-Connecting-IP") ?? "");

  return fetch(`https://${region}.i.posthog.com${target}`, {
    method: request.method,
    headers,
    body: request.method === "GET" || request.method === "HEAD" ? null : await request.arrayBuffer(),
    redirect: request.redirect,
  });
}
