import { PAGE_DATE, REPO, SITE } from "../data/metrics";

/** Head tags shared by every page. Page head() functions spread these and add their own. */
export const baseMeta = [
  { name: "theme-color", content: "#F7F7F4" },
  { name: "color-scheme", content: "light" },
];

export const baseLinks = [
  { rel: "icon", href: "/favicon.svg", type: "image/svg+xml" },
  { rel: "apple-touch-icon", href: "/apple-touch-icon.png" },
];

export const jsonLd = JSON.stringify({
  "@context": "https://schema.org",
  "@graph": [
    { "@type": "WebSite", "@id": `${SITE}/#website`, name: "EraLLM", url: `${SITE}/`, inLanguage: "en" },
    {
      "@type": "SoftwareSourceCode",
      "@id": `${SITE}/#software`,
      name: "EraLLM",
      description:
        "Open-source low-bit LLM quantization, a language-neutral checkpoint format contract, and a native Rust inference runtime for NVIDIA CUDA and Apple Metal.",
      url: `${SITE}/`,
      codeRepository: REPO,
      programmingLanguage: ["Rust", "Python", "CUDA", "Metal Shading Language"],
      license: "https://www.apache.org/licenses/LICENSE-2.0",
      dateModified: PAGE_DATE,
      isAccessibleForFree: true,
    },
  ],
});
