import type { ReactNode } from "react";
import "../styles/about.css";

/** Unknown legal details are shown as highlighted placeholders, never invented. */
const Ph = ({ children }: { children: ReactNode }) => <span className="ph">[{children}]</span>;

interface Section {
  id: string;
  title: string;
  body: ReactNode;
}

const PRIVACY: Section[] = [
  {
    id: "who",
    title: "Who we are",
    body: (
      <p>
        ASTRA is a university project (Engineering Design and Innovation) run by <Ph>Project team or institution name</Ph>.
        For this policy, the data fiduciary is <Ph>Legal name of the responsible person or institution</Ph>, reachable at{" "}
        <Ph>Contact email</Ph>.
      </p>
    ),
  },
  {
    id: "what",
    title: "What this site collects",
    body: (
      <>
        <p>
          ASTRA has no accounts, sign-up forms, newsletters, payments or analytics. The site does not ask for your name,
          email or any other personal data.
        </p>
        <p>When you use the Studio, your browser sends the ASTRA backend only what is needed to run a reconstruction:</p>
        <ul>
          <li>the scene identifier, the two scan numbers and the region box you selected;</li>
          <li>the methods and t values you chose, and the export format if you download a file.</li>
        </ul>
        <p>
          Like any web server, the machine hosting the site and backend may record standard request logs (IP address,
          time, requested address, browser type). <Ph>State whether logs are kept, where, and for how long</Ph>.
        </p>
      </>
    ),
  },
  {
    id: "why",
    title: "Why it is used",
    body: (
      <p>
        Request data is used only to compute and return the reconstruction you asked for, and server logs only to keep
        the service running and secure. Nothing is used for advertising, profiling or sale.
      </p>
    ),
  },
  {
    id: "cookies",
    title: "Cookies and local storage",
    body: (
      <p>
        ASTRA sets no cookies and uses no tracking technologies. Fonts are served from the site itself, so no
        third-party font service sees your visit.
      </p>
    ),
  },
  {
    id: "sharing",
    title: "Sharing",
    body: (
      <p>
        Request data is not shared with third parties. Satellite images shown on the site come from NOAA's public
        archive, but your requests are handled by the ASTRA backend and are not sent to NOAA. <Ph>If the site is hosted
        with a provider, name it here</Ph>.
      </p>
    ),
  },
  {
    id: "retention",
    title: "How long data is kept",
    body: (
      <p>
        Reconstruction results may be cached in the backend's memory to answer repeat requests faster, and are cleared
        when the backend restarts. They contain only satellite data and the parameters above. <Ph>Log retention period</Ph>.
      </p>
    ),
  },
  {
    id: "rights",
    title: "Your rights",
    body: (
      <p>
        Under India's Digital Personal Data Protection Act, 2023, you may ask for access to, correction of, or erasure
        of personal data we hold about you, and you may raise a grievance. Because ASTRA does not collect personal data
        beyond possible server logs, most requests will concern those logs. Write to <Ph>Contact email</Ph>; we aim to
        reply within <Ph>number</Ph> days. If you are not satisfied, you may approach the Data Protection Board of India.
      </p>
    ),
  },
  {
    id: "children",
    title: "Children",
    body: <p>ASTRA is a research and teaching tool and is not directed at children. It does not knowingly process children's personal data.</p>,
  },
  {
    id: "changes",
    title: "Changes to this policy",
    body: <p>If this policy changes, the new version will be posted on this page with a new date at the top.</p>,
  },
  {
    id: "contact",
    title: "Contact",
    body: (
      <p>
        <Ph>Contact email</Ph>, <Ph>Postal address of the institution</Ph>.
      </p>
    ),
  },
];

const TERMS: Section[] = [
  {
    id: "accept",
    title: "Acceptance",
    body: <p>By using ASTRA you agree to these terms. If you do not agree, please do not use the site.</p>,
  },
  {
    id: "service",
    title: "What ASTRA is",
    body: (
      <p>
        ASTRA is a university research project that reconstructs infrared satellite frames between two real GOES-16
        scans and measures the result against real scans. It is provided for education and research.
      </p>
    ),
  },
  {
    id: "not-forecast",
    title: "Not a forecast or warning service",
    body: (
      <p>
        Reconstructed frames are estimates, clearly marked RECONSTRUCTED. They are not observations, forecasts or
        warnings and must not be used for safety-of-life, aviation, marine or emergency decisions. For official
        information consult your national meteorological service.
      </p>
    ),
  },
  {
    id: "use",
    title: "Acceptable use",
    body: (
      <ul>
        <li>Do not overload, probe or attack the backend, or try to bypass its limits.</li>
        <li>Do not present reconstructed frames as real satellite observations.</li>
        <li>Do not use the service for unlawful purposes.</li>
      </ul>
    ),
  },
  {
    id: "ip",
    title: "Data and intellectual property",
    body: (
      <p>
        GOES-16 data is distributed by NOAA. Practical-RIFE is used under the MIT License (Copyright (c) 2021 hzwer).
        The GOES-R 3D model is from NASA. The ASTRA code and site design belong to <Ph>Rights holder</Ph>, licensed under{" "}
        <Ph>Licence, if any</Ph>. Please credit ASTRA and the data sources when you share exports.
      </p>
    ),
  },
  {
    id: "warranty",
    title: "No warranty",
    body: (
      <p>
        ASTRA is provided as is, without warranties of any kind, including accuracy, availability or fitness for a
        particular purpose. The backend may be offline at any time.
      </p>
    ),
  },
  {
    id: "liability",
    title: "Limitation of liability",
    body: (
      <p>
        To the extent permitted by law, the project team is not liable for any loss arising from use of, or reliance
        on, the site or its outputs.
      </p>
    ),
  },
  {
    id: "termination",
    title: "Suspension",
    body: <p>Access may be limited or withdrawn at any time, for example for maintenance or misuse.</p>,
  },
  {
    id: "law",
    title: "Governing law",
    body: (
      <p>
        These terms are governed by the laws of India. Courts at <Ph>Governing jurisdiction</Ph> have jurisdiction.
      </p>
    ),
  },
  {
    id: "contact",
    title: "Contact",
    body: (
      <p>
        <Ph>Contact email</Ph>.
      </p>
    ),
  },
];

export default function Legal({ doc }: { doc: "privacy" | "terms" | string }) {
  const isPrivacy = doc === "privacy";
  const sections = isPrivacy ? PRIVACY : TERMS;
  return (
    <div className="page">
      <div className="wrap legal">
        <nav aria-label="On this page">
          <strong>On this page</strong>
          <ol>
            {sections.map((s) => (
              <li key={s.id}>
                <a href={`#${s.id}`}>{s.title}</a>
              </li>
            ))}
          </ol>
        </nav>
        <article>
          <h1 className="display">{isPrivacy ? "Privacy Policy" : "Terms and Conditions"}</h1>
          <p className="updated">
            Last updated: <Ph>Effective date</Ph>
          </p>
          {sections.map((s) => (
            <section key={s.id}>
              <h2 id={s.id}>{s.title}</h2>
              {s.body}
            </section>
          ))}
        </article>
      </div>
    </div>
  );
}
