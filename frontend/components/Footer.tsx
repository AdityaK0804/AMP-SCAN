import Link from "next/link";
import Mark from "./Mark";
import coordinates from "@/lib/ubiquitin.json";

const backbone = coordinates
  .filter((p) => p[4])
  .map(([x, y, z]) => [
    Number(x) + Number(z) * 0.45,
    Number(y) - Number(z) * 0.13,
  ]);
const path = backbone
  .map(([x, y], i) => (i ? "L" : "M") + x + " " + y)
  .join(" ");

export default function Footer() {
  return (
    <footer className="siteFoot">
      <svg
        aria-hidden="true"
        className="footTrace"
        viewBox="0 0 72 54"
        fill="none"
      >
        <g transform="translate(0 3) rotate(-17 30 28)" stroke="currentColor">
          <path d={path} strokeWidth=".14" />
          {backbone.map(([x, y], i) => (
            <circle
              key={i}
              cx={x}
              cy={y}
              r={i % 5 === 0 ? 0.7 : 0.43}
              fill="var(--foot)"
              strokeWidth=".12"
            />
          ))}
        </g>
      </svg>
      <section>
        <div>
          <Link className="signature" href="/">
            <Mark />
            AMPscan
          </Link>
          <p>
            Built by <strong>BioXtreme</strong>
          </p>
        </div>
        <nav aria-label="Footer">
          <Link href="/about">Methods</Link>
          <Link href="/metrics">Benchmarks</Link>
          <Link href="/predict">Classify</Link>
          <a href="https://github.com/AdityaK0804/AMP-SCAN">GitHub ↗</a>
        </nav>
      </section>
      <section>
        <p>
          For research use. Computational predictions require experimental
          validation.
        </p>
        <a href="#top">Back to top ↑</a>
      </section>
    </footer>
  );
}
