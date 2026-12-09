import { useState } from "react";
import { track } from "../lib/analytics";

export default function CopyButton({ text, label = "Copy", name = "code" }: { text: string; label?: string; name?: string }) {
  const [state, setState] = useState<"idle" | "done" | "fail">("idle");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setState("done");
      void track("code_copied", { block: name });
    } catch {
      setState("fail");
    }
    window.setTimeout(() => setState("idle"), 1600);
  };
  return (
    <button type="button" className="copy" onClick={copy} aria-live="polite">
      {state === "done" ? "Copied" : state === "fail" ? "Select and copy" : label}
    </button>
  );
}
