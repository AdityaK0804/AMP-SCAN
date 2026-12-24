export default function Flask() {
  return (
    <svg className="vessel" viewBox="0 0 360 360" aria-hidden="true">
      <defs>
        <linearGradient id="glass">
          <stop stopColor="#fff" stopOpacity=".35" />
          <stop offset=".3" stopColor="#fff" stopOpacity=".04" />
          <stop offset=".78" stopColor="#b8ffee" stopOpacity=".14" />
          <stop offset="1" stopColor="#edffea" stopOpacity=".55" />
        </linearGradient>
        <linearGradient id="liquid" x2="0" y2="1">
          <stop stopColor="#ffdf83" />
          <stop offset="1" stopColor="#f54a26" />
        </linearGradient>
        <clipPath id="flaskCut">
          <path d="M150 38V123L70 261Q54 293 90 293H270Q306 293 290 261L210 123V38Z" />
        </clipPath>
      </defs>
      <ellipse
        cx="180"
        cy="327"
        rx="154"
        ry="20"
        fill="#011712"
        opacity=".55"
      />
      <rect
        x="46"
        y="291"
        width="268"
        height="38"
        rx="12"
        fill="#172922"
        stroke="#98af96"
      />
      <rect
        x="61"
        y="294"
        width="238"
        height="7"
        rx="4"
        fill="#ed8554"
        className="heater"
      />
      <circle cx="275" cy="314" r="8" fill="#bfc5ad" />
      <path stroke="#172922" strokeWidth="2" d="M275 314l4 -6" />
      {[0, 1, 2, 3, 4].map((i) => (
        <path key={i} stroke="#adb59d" d={"M" + (70 + i * 8) + " 311v7"} />
      ))}
      <g clipPath="url(#flaskCut)">
        <path
          fill="url(#liquid)"
          className="fluid"
          d="M10 221 Q50 195 100 212T200 212T300 212T400 212V325H10Z"
        />
        {Array.from({ length: 24 }, (_, i) => (
          <circle
            key={i}
            className="fizz"
            style={{ animationDelay: -i * 0.21 + "s" }}
            cx={105 + ((i * 47) % 150)}
            cy={285 - (i % 5) * 3}
            r={2 + (i % 6)}
            fill="#fff2b4"
            opacity=".7"
          />
        ))}
        <rect width="360" height="300" fill="url(#glass)" />
      </g>
      <path
        d="M150 38V123L70 261Q54 293 90 293H270Q306 293 290 261L210 123V38"
        stroke="#dcfff3"
        strokeWidth="3"
        fill="none"
      />
      <path
        d="M164 56V126L100 239"
        stroke="white"
        strokeOpacity=".62"
        strokeWidth="7"
        strokeLinecap="round"
        fill="none"
      />
      <rect
        x="140"
        y="26"
        width="80"
        height="15"
        rx="7"
        stroke="#dcfff3"
        strokeWidth="3"
        fill="url(#glass)"
      />
      {[0, 1, 2, 3, 4, 5].map((i) => (
        <path
          key={i}
          stroke="#fff"
          strokeWidth="2"
          d={
            "M" +
            (210 + 9 * i) +
            " " +
            (150 + 16 * i) +
            "h-" +
            (i % 2 ? 12 : 23)
          }
        />
      ))}
    </svg>
  );
}
