"use client";

import { usePathname } from "next/navigation";
import Nav from "./Nav";
import Footer from "./Footer";

export default function Shell({ children }: { children: React.ReactNode }) {
  const path = usePathname();
  if (path === "/studio" || path === "/predict") return <>{children}</>;
  if (["/", "/pulse", "/folio"].includes(path)) return <main>{children}</main>;
  return (
    <div id="top" className="workspace">
      <Nav />
      <main className="relative mx-auto w-full max-w-7xl flex-1 px-4 py-10">
        {children}
      </main>
      <Footer />
    </div>
  );
}
