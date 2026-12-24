export default function Mark() {
  return (
    <svg
      className="ribbonMark"
      width="44"
      height="44"
      viewBox="0 0 48 48"
      aria-hidden="true"
    >
      <path
        fill="currentColor"
        d="M7 35Q7 24 15 23L29 26Q36 28 39 37C29 32 15 36 7 35M13 19L20 5Q24 0 32 6L27 14Q25 11 23 15L19 21Z"
      />
      <path
        fill="var(--ribbon-light,#ed7044)"
        d="M23 3C30 1 33 5 35 11L46 39L36 42L27 15Q25 6 23 3M7 34L12 21C14 16 21 19 28 12L24 22C21 28 12 24 7 34M1 45L5 35C8 29 17 33 22 28L18 37C15 42 7 38 1 45"
      />
      <circle fill="currentColor" cx="41" cy="40" r="5.5" />
    </svg>
  );
}
