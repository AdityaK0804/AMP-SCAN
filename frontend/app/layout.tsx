import type { Metadata } from "next";

import "./globals.css";

import "./design.css";
import Shell from "@/components/Shell";
import { ThemeProvider } from "@/lib/theme";

export const metadata: Metadata = {
  title: "AMPscan | Peptide research",
  description:
    "Explore AMPscan model performance, calibration and data integrity.",
};

const themeBoot = `
try {
  var t = localStorage.getItem('ampscan-theme');
  if (t !== 'dark') document.documentElement.classList.remove('dark');
  else document.documentElement.classList.add('dark');
  document.documentElement.classList.remove('reduce-motion');
} catch (e) {}
`;

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeBoot }} />
      </head>
      <body className="flex min-h-screen flex-col antialiased">
        <ThemeProvider>
          <Shell>{children}</Shell>
        </ThemeProvider>
      </body>
    </html>
  );
}
