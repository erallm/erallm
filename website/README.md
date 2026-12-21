# erallm.dev

Source of [erallm.dev](https://erallm.dev). A [Void](https://github.com/voidzero-dev/void) project (Vite 8 + React 19) with `output: "static"`: the page prerenders to HTML at build time and only a few islands ship JavaScript (Pareto chart, memory fit slider with the wish form, copy buttons, analytics loader). No web fonts, no inline script or style, and strict CSP (`script-src` allows only `'self'` and Cloudflare's SRI-verified Web Analytics beacon).

```text
website/
  bootstrap.sh          Installs dependencies outside the scanned tree (see below)
  package.json          Pinned versions; package-lock.json is committed
  vite.config.ts        voidPlugin() + voidReact()
  void.config.ts        Static output, site-wide head defaults
  pages/
    index.island.tsx    The home page (island page: static HTML, partial hydration)
    index.server.ts     head(): title, description, canonical, Open Graph, JSON-LD
    _not-found.tsx      Prerendered to 404.html
  src/
    data/metrics.ts     The only place numbers live
    islands/            ParetoChart, FitPicker, CopyButton, Analytics
    components/         Static sections, header, footer, marker glyphs, Wish form
    lib/analytics.ts    PostHog loader and track(); inert without VITE_POSTHOG_KEY
    styles/site.css     The whole stylesheet
  functions/
    relay/[[path]].ts   Pages Function: same-origin PostHog proxy at /relay/*
  public/               Copied as-is: _headers, _redirects, robots.txt, sitemap.xml,
                        llms.txt, .well-known/, favicon, og.png, fig/ (2 figures hotlinked by the HF Model Cards under docs/hf_model_cards/)
  og-src/og.html        Source of public/og.png (not deployed)
```

## Setup

Supported Node versions follow `engines` in `package.json`: 24.22+ on the 24 line, or 26.12+. CI (`.github/workflows/site.yml`) installs the latest Node 26 release.

```bash
cd website
./bootstrap.sh          # npm ci into ../target/website, then symlinks node_modules, dist, .void
npm run dev             # http://localhost:5173
npm run typecheck       # tsc only
npm run lint            # oxlint, config in .oxlintrc.json; warnings fail
npm run check           # typecheck + lint; run before committing
npm run build           # writes dist/client/
```

Never run `npm install` inside `website/`; use `./bootstrap.sh install -E <pkg>@<version>` so the lock file is updated in place. `npm run ...` is fine.

Why the symlinks: the repository privacy scan (`scripts/hygiene_checks.py`) walks every directory except a fixed skip list that does not yet include `node_modules`, `dist` or `.void`. Void's code generator writes absolute host paths into `.void/` and `.cloudflare/`, and `node_modules` contains thousands of files the scan would flag. Keeping the real directories under the ignored `target/website/` keeps `./scripts/check.sh fast` green. The build script deletes `.cloudflare/` (Worker output, not needed for a static deploy). Once `scripts/` unfreezes, adding the three names to `skip_dirs` removes the need for this.

npm skips dependency install scripts by default (`workerd`, used only by `void deploy` and the Worker dev runtime). The static build does not need them.

## Preview the production build

```bash
cd website/dist/client
python3 -m http.server 8765 --bind 127.0.0.1
```

`_headers` and `_redirects` only apply on Cloudflare. To test them locally, run `npx wrangler pages dev dist/client` from `website/`.

## Deploy

Deploys run in CI only, from [`.github/workflows/site.yml`](../.github/workflows/site.yml); never deploy from a laptop. Every push or pull request touching `website/**`, `eval/published/**`, `docs/hf_model_cards/**`, `Cargo.toml`, or the release/surface check scripts runs `npm ci`, typecheck, build, `surface_checks.py site-commands` and `site-content`, and a gate that fails on inline `style` attributes, inline scripts other than JSON-LD, or host paths in `dist/client`. Then:

- Pull request from this repository: preview at `https://pr-<number>.erallm-site.pages.dev`, linked from the run summary and the `site-preview` environment.
- Push to `main`: production deploy to `erallm.dev` through the `site-production` environment; fails closed if `CLOUDFLARE_API_TOKEN` or `CLOUDFLARE_ACCOUNT_ID` is missing.
- Pull request from an external fork: build and verify only.

For end-to-end release, metrics refresh, and post-deploy live verification (`python3 scripts/release.py verify-live`), follow [docs/release_workflows/README.md](../docs/release_workflows/README.md).

One-time setup, by an owner of the Cloudflare account that holds the `erallm.dev` zone:

1. Create the Pages project once: `npx wrangler pages project create erallm-site --production-branch main` (or in the dashboard as a Direct Upload project).
2. Create an API token with **Account → Cloudflare Pages → Edit** and add repository secrets `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`.
3. In **Workers & Pages → erallm-site → Custom domains**, add `erallm.dev` and `www.erallm.dev`. Add a **Redirect Rule** (`www.erallm.dev/*` → `https://erallm.dev/${1}`, 301) and turn on **Always Use HTTPS**.

## Analytics (PostHog + Cloudflare Web Analytics)

`src/lib/analytics.ts` loads `posthog-js` after the page loads, and only when the build has `VITE_POSTHOG_KEY`. Without it (local builds, forks) the SDK is tree-shaken out entirely. With it, the SDK adds about 130 KB gzip, fetched after first paint.

- Privacy: `cookieless_mode: "always"` (no cookies or localStorage; PostHog derives visitor identity from a server-side hash), Do Not Track respected, no session replay, surveys or external scripts. The wish form collects platform, memory size and two optional free-text fields; no email.
- Transport: the SDK posts to `/relay/*` on erallm.dev, which `functions/relay/[[path]].ts` forwards to PostHog. `connect-src` stays `'self'`.
- Events: `$pageview`, `$pageleave`, autocapture clicks, plus `fit_checked`, `wish_submitted`, `pareto_point_pinned`, `pareto_metric_changed`, `code_copied`, `outbound_click` (`dest` is `github`, `huggingface` or the hostname; `placement` is the enclosing section id, `header`, `footer` or `other`; sent instantly so it survives navigation).
- Cloudflare Web Analytics (Core Web Vitals / RUM): enabled via Cloudflare **Automatic Setup** on the proxied `erallm.dev` zone rather than a manual HTML snippet, so Cloudflare injects `https://static.cloudflareinsights.com/beacon.min.js/v...` with automatic `sha512` Subresource Integrity (SRI) and reports to same-origin `/cdn-cgi/rum`. `public/_headers` permits `https://static.cloudflareinsights.com` in `script-src` (origin-scoped so versioned `/beacon.min.js/v...` paths match W3C CSP3 path rules) while keeping `connect-src 'self'`.

Setup: create a PostHog project, turn on **cookieless mode** in its settings (otherwise PostHog drops cookieless events), then set repository variables `POSTHOG_KEY` (`phc_...`) and `POSTHOG_REGION` (`us` or `eu`), and the Pages environment variable `POSTHOG_REGION` for the relay.

Do not also connect the Pages project to Git: the workflow is the single deploy path, so every deploy passes the same gate. `void deploy` targets Void's own platform and is not used here.

## Editing rules

- Canonical data sources: benchmark numbers and exported checkpoints come from `eval/published/metrics.json`; `VERSION` in `src/data/metrics.ts` comes from `Cargo.toml` (`workspace.package.version`) via `scripts/release.py prepare`.
- Within `website/`, numbers live in `src/data/metrics.ts` (read directly by hero, footer, metadata, and charts). Hand-written prose that repeats numbers lives in `src/components/sections.tsx`, `public/llms.txt`, and `og-src/og.html` (rendered to `public/og.png`). When numbers or exported checkpoints change, update `eval/published/metrics.json`, `src/data/metrics.ts`, that prose, `public/llms.txt`, `README.md`, and every exported checkpoint Model Card under `docs/hf_model_cards/` in the same PR, then run `python3 scripts/metrics_checks.py check .` plus `surface_checks.py site-commands` and `site-content` against `website/dist/client` (see [docs/release_workflows/README.md](../docs/release_workflows/README.md)).
- Never add a number that is not in the evidence. Unmeasured device results stay explicitly marked (`pending` or `unsupported`).
- Hashed files under `/assets/` are cached for a year as immutable. Figures under `/fig/` are cached for a day; give a changed figure a new filename.
- The CSP allows same-origin scripts and styles plus Cloudflare's auto-injected Web Analytics beacon (`https://static.cloudflareinsights.com`); `connect-src` stays `'self'`. Do not use React `style` props in server-rendered markup (they become inline `style` attributes), inline `<script>` code, or third-party embeds. Size bars with SVG attributes instead. JSON data blocks (`application/ld+json`) are fine.
- After `npm run build`, confirm `dist/client/index.html` has no `<script>` without `src` other than the JSON-LD block and no `style="` attribute.
- Keep `<title>` 30-60 characters and the meta description 120-160 characters; keep one `<h1>`.
- Re-render `og.png` after editing `og-src/og.html` with headless Chrome at a 1200x630 window.

## Mark

The EraLLM mark reads as the letters of the name: a bar joined to the left leg (an l), two detached legs that complete an m, and, turned 90 degrees, an E whose middle arm is the short one. Grid of 28x21 units: legs 6 wide with 5-unit gaps, bar 6 high, a 2-unit slit between the bar and the detached legs (the slit stays open at 16 px; at 1 unit it closes), middle leg 2 units shorter than the outer legs. One path, black and white only: ink `#0B1220` on light grounds (the component uses `currentColor`), white on dark. Sharp corners, no gradient. The blue accent stays in the page, not in the mark.

- Source of truth: `MARK_PATH` in `src/components/glyph.tsx` (centred on 0,0; viewBox `-14 -10.5 28 21`). `public/favicon.svg` and `og-src/og.html` inline the same path; the favicon switches to white under `prefers-color-scheme: dark` so it stays visible in dark browser tabs.
- `public/apple-touch-icon.png` is the white mark on a full-bleed `#0B1220` square (180x180, mark at 70% of the width; iOS rounds the corners). Re-render it and `og.png` with headless Chrome after changing the path.

## Why the site lives in this repository

Decision for the pre-launch period: keep `website/` here.

- For: the numbers on the site and in `README.md` change in the same pull request and pass the same privacy scan; reviewers see claim changes next to the evidence.
- Against: site commits add to the main repository's history, figure binaries (about 190 KB) grow every clone, and the Node toolchain needs the symlink workaround above. Site-only pushes trigger CI until `website/**` is path-filtered.
- Exit: the directory has no imports from the rest of the repository, so `git subtree split --prefix website` moves it to a separate `erallm-site` repository with its history.
