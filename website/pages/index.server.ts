import { defineHead } from "void";
import { BASE, HEADLINE, SITE, comparisons, gib, rtx4090Rows } from "../src/data/metrics";
import { baseLinks, baseMeta, jsonLd } from "../src/head/shared";

const title = "EraLLM: low-bit LLM quantization and native runtime";
const disk = `${gib(HEADLINE.disk)} GiB`;
const kl = HEADLINE.kl.toFixed(4);
const tps = rtx4090Rows.find((r) => r.name === HEADLINE.name)!.text512.toFixed(1);
const vs = comparisons.e42!;
const pub = `${Math.abs(vs.klDeltaPct).toFixed(1)}% lower Public 530k KL than UD-Q4_K_XL`;
const description = `Open-source LLM quantization and a native Rust runtime. ${BASE} in ${disk} with ${pub}, ${tps} tok/s on one RTX 4090.`;
const ogTitle = `EraLLM: ${BASE} in ${disk}, one checkpoint for RTX 4090 and Apple Silicon`;
const ogDescription = `Full-vocab FP64 KL vs the FP32 teacher: ${kl} Public 530k KL, ${Math.abs(vs.klDeltaPct).toFixed(1)}% lower than UD-Q4_K_XL at ${vs.diskSavedGib.toFixed(2)} GiB smaller (Chat 152i macro KL ${vs.chatDeltaPct.toFixed(1)}% higher); ${tps} tok/s decode on one RTX 4090.`;

export const head = defineHead(() => ({
  title,
  titleTemplate: "",
  meta: [
    { name: "description", content: description },
    ...baseMeta,
    { property: "og:type", content: "website" },
    { property: "og:site_name", content: "EraLLM" },
    { property: "og:url", content: `${SITE}/` },
    { property: "og:title", content: ogTitle },
    { property: "og:description", content: ogDescription },
    { property: "og:image", content: `${SITE}/og.png` },
    { property: "og:image:width", content: "1200" },
    { property: "og:image:height", content: "630" },
    { property: "og:image:alt", content: `EraLLM ${HEADLINE.short}: ${disk}, ${kl} Public 530k KL, ${tps} tok/s on RTX 4090` },
    { name: "twitter:card", content: "summary_large_image" },
    { name: "twitter:title", content: title },
    { name: "twitter:description", content: `${BASE} in ${disk} with ${pub}, ${tps} tok/s on one RTX 4090.` },
    { name: "twitter:image", content: `${SITE}/og.png` },
  ],
  link: [{ rel: "canonical", href: `${SITE}/` }, ...baseLinks],
  script: [{ type: "application/ld+json", innerHTML: jsonLd }],
}));
