import { defineHead } from "void";
import { SITE } from "../src/data/metrics";
import { baseLinks, baseMeta, jsonLd } from "../src/head/shared";

export const head = defineHead(() => ({
  title: "Page not found · EraLLM quantization and runtime",
  titleTemplate: "",
  meta: [
    { name: "description", content: "This page does not exist on erallm.dev. EraLLM publishes measured low-bit LLM quantization results, a format contract and a native Rust runtime." },
    { name: "robots", content: "noindex" },
    ...baseMeta,
  ],
  link: [{ rel: "canonical", href: `${SITE}/` }, ...baseLinks],
  script: [{ type: "application/ld+json", innerHTML: jsonLd }],
}));
