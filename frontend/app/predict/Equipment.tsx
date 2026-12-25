import Flask from "@/components/Flask";

import dynamic from "next/dynamic";
const Microscope = dynamic(() => import("./Microscope"), { ssr: false });
export function Tools({ scope }: { scope: boolean }) {
  if (scope)
    return (
      <div aria-hidden="true" className="tools sterile">
        <div className="slideRack">
          {Array.from({ length: 7 }, (_, i) => (
            <i key={i} />
          ))}
        </div>
        <div className="pipettes">
          {[0, 1, 2].map((i) => (
            <i key={i} />
          ))}
        </div>
      </div>
    );
  return (
    <div className="tools" aria-hidden="true">
      <div className="tubes">
        {[1, 2, 3, 4].map((i) => (
          <i key={i} />
        ))}
      </div>
      <div className="inkJar" />
      <div className="penCup">
        <b />
        <b />
        <b />
      </div>
    </div>
  );
}
export function Apparatus({
  scope,
  moving,
  paused = false,
}: {
  scope: boolean;
  moving: boolean;
  paused?: boolean;
}) {
  return scope ? (
    <>
      <Microscope moving={moving} paused={paused} />
      <svg className="optic" aria-hidden="true" viewBox="0 0 360 360">
        <defs>
          <linearGradient id="brass">
            <stop stopColor="#673b14" />
            <stop offset=".22" stopColor="#d29849" />
            <stop offset=".38" stopColor="#fff0a5" />
            <stop offset=".54" stopColor="#c2863b" />
            <stop offset=".87" stopColor="#895124" />
            <stop offset="1" stopColor="#eaba68" />
          </linearGradient>
          <linearGradient id="ebony">
            <stop stopColor="#081812" />
            <stop offset=".38" stopColor="#466054" />
            <stop offset="1" stopColor="#091811" />
          </linearGradient>
        </defs>
        <ellipse
          fill="#170e09"
          opacity=".65"
          cx="185"
          cy="331"
          rx="145"
          ry="14"
        />
        <path
          d="M210 309 Q300 272 274 164Q263 123 204 107"
          fill="none"
          stroke="#1c130e"
          strokeWidth="50"
        />
        <path
          d="M210 309 Q300 272 274 164Q263 123 204 107"
          fill="none"
          stroke="url(#brass)"
          strokeWidth="43"
        />
        <path
          fill="url(#ebony)"
          stroke="#d9a75c"
          strokeWidth="3"
          d="M59 327L76 304H156L200 267L263 304H295L310 327Q196 340 59 327Z"
        />
        <ellipse
          className="lensLight"
          cx="148"
          cy="286"
          rx="36"
          ry="13"
          fill="#fff0a3"
          stroke="#ae722f"
          strokeWidth="6"
        />
        <rect
          x="76"
          y="229"
          width="187"
          height="16"
          rx="4"
          fill="url(#ebony)"
          stroke="#dda851"
          strokeWidth="3"
        />
        <rect x="105" y="222" width="87" height="6" rx="3" fill="#cbefcd" />
        <g
          transform="rotate(21 160 161)"
          fill="url(#brass)"
          stroke="#563312"
          strokeWidth="2"
        >
          <rect
            x="144"
            y="21"
            width="40"
            height="54"
            rx="4"
            fill="url(#ebony)"
          />
          <rect
            x="138"
            y="12"
            width="52"
            height="17"
            rx="6"
            fill="url(#ebony)"
          />
          <rect x="128" y="60" width="70" height="106" rx="7" />
          {[60, 70, 154, 163].map((y) => (
            <rect key={y} x="123" y={y} width="80" height="8" rx="3" />
          ))}
          <rect x="126" y="172" width="22" height="28" />
          <rect x="154" y="172" width="24" height="42" />
          <rect x="153" y="202" width="26" height="12" fill="url(#ebony)" />
        </g>
        {[33, 23, 12].map((r, i) => (
          <circle
            key={r}
            cx="223"
            cy="140"
            r={r}
            fill={i % 2 ? "url(#ebony)" : "url(#brass)"}
            stroke="#472717"
            strokeWidth="2"
          />
        ))}
      </svg>
    </>
  ) : (
    <div className="retort">
      <svg viewBox="0 0 490 360" className="piping" aria-hidden="true">
        {["#3d2310", "#ba7137", "#ffd899"].map((s, i) => (
          <path
            key={s}
            stroke={s}
            strokeWidth={[19, 13, 3][i]}
            transform={"translate(0 " + (i === 2 ? -4 : 0) + ")"}
            fill="none"
            d="M180 39V17C180 -26 253 -27 253 18V68C253 122 337 122 337 68V51C337 18 389 18 389 51V196Q389 222 420 222H480"
          />
        ))}
        <path
          className="flow"
          fill="none"
          stroke="#fff3a0"
          strokeWidth="5"
          d="M180 39V17C180 -26 253 -27 253 18V68C253 122 337 122 337 68V51C337 18 389 18 389 51V196Q389 222 420 222H480"
        />
        <circle
          cx="389"
          cy="141"
          r="30"
          stroke="#80431e"
          strokeWidth="8"
          fill="#fff2ca"
        />
        <path
          className="needle"
          stroke="#ae3c24"
          strokeWidth="4"
          d="M389 141l-17 -9"
        />
        <circle cx="389" cy="141" r="5" fill="#37281e" />
      </svg>
      <Flask />
    </div>
  );
}
