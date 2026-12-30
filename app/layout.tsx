import type { Metadata } from "next";
import "./globals.css";

const title = "Tolerance-Averaged Synthesis of Coupled Wrist–Wingtip Paths for a Three-Joint Falcon-Inspired Flapping-Wing Mechanism";
const description = "Synthesis of a falcon-inspired wrist-folding flapping-wing linkage: recordings, designs, figures, code and data.";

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
