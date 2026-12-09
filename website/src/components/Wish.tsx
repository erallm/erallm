import { useId, useState, type FormEvent } from "react";
import { track } from "../lib/analytics";

interface Props {
  platform: string;
  platformLabel: string;
  memoryGb: number;
  /** "tight" | "none": nothing fits comfortably. "roomy": everything published uses under half the memory. */
  verdict: string;
}

const MODEL_MAX = 80;
const NOTE_MAX = 200;

type Phase = "closed" | "open" | "sending" | "sent" | "off";

export default function Wish({ platform, platformLabel, memoryGb, verdict }: Props) {
  const id = useId();
  const [phase, setPhase] = useState<Phase>("closed");
  const [model, setModel] = useState("");
  const [note, setNote] = useState("");

  const prompt =
    verdict === "roomy"
      ? `Want a larger checkpoint for ${memoryGb} GB?`
      : `Want a checkpoint that fits ${memoryGb} GB?`;

  if (phase === "closed") {
    return (
      <div className="wish">
        <span>{prompt}</span>
        <button type="button" className="btn wish__open" onClick={() => setPhase("open")}>Make a wish</button>
      </div>
    );
  }

  if (phase === "sent" || phase === "off") {
    return (
      <p className="wish wish__done" role="status">
        {phase === "sent"
          ? `Wish recorded for ${platformLabel}, ${memoryGb} GB. Wishes help decide which base models and rates we publish next.`
          : "Wishes are not recorded in this build."}
      </p>
    );
  }

  const submit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    if (form.get("website")) return; // honeypot: humans never see this field
    setPhase("sending");
    const ok = await track(
      "wish_submitted",
      {
        platform,
        memory_gb: memoryGb,
        verdict,
        wanted_model: model.trim().slice(0, MODEL_MAX),
        note: note.trim().slice(0, NOTE_MAX),
      },
      true,
    );
    setPhase(ok ? "sent" : "off");
  };

  return (
    <form className="wish wish__form" onSubmit={submit}>
      <p className="wish__ctx">
        <b>{platformLabel} · {memoryGb} GB</b> is sent with your wish. No email, no account, no cookies.
      </p>
      <label htmlFor={`${id}-m`}>Which model would you run? <span className="muted">optional</span></label>
      <input
        id={`${id}-m`}
        type="text"
        maxLength={MODEL_MAX}
        value={model}
        onChange={(e) => setModel(e.target.value)}
        placeholder="e.g. a coding model, a larger MoE"
        autoComplete="off"
      />
      <label htmlFor={`${id}-n`}>Anything else? <span className="muted">optional</span></label>
      <textarea id={`${id}-n`} maxLength={NOTE_MAX} rows={2} value={note} onChange={(e) => setNote(e.target.value)} />
      <input className="wish__hp" type="text" name="website" tabIndex={-1} autoComplete="off" aria-hidden="true" />
      <div className="wish__actions">
        <button type="submit" className="btn btn--ink" disabled={phase === "sending"}>{phase === "sending" ? "Sending" : "Send wish"}</button>
        <button type="button" className="btn" onClick={() => setPhase("closed")}>Cancel</button>
      </div>
    </form>
  );
}
