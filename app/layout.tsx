import type { Metadata } from "next";
import "./globals.css";

const title = "Coupled Wrist–Wingtip Path Synthesis for a Three-Joint Falcon-Inspired Flapping-Wing Mechanism";
const description = "Body-referenced falcon path reconstruction, coupled wrist–wingtip mechanism synthesis, deterministic replay, the periodic-L6 extension, code, and source data.";

export const metadata: Metadata = {
  metadataBase: new URL("https://yihaodong12.github.io/Falcon-Mechanism-Supplementary/"),
  title,
  description,
  icons: { icon: "favicon.svg" },
  openGraph: { title, description },
  twitter: { card: "summary", title, description },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body className="nature-type">{children}</body></html>;
}
