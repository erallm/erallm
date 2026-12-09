import "../src/styles/site.css";
import { Footer, Header } from "../src/components/chrome";

export default function NotFound() {
  return (
    <>
      <Header />
      <main className="wrap nf">
        <p className="kicker">404</p>
        <h1>Page not found</h1>
        <p>This address does not exist on erallm.dev. The measurements, install steps and roadmap are on the home page.</p>
        <a className="btn btn--ink" href="/">Back to erallm.dev →</a>
      </main>
      <Footer />
    </>
  );
}
