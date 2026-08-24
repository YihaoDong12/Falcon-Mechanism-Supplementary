import type { Metadata } from "next";
import "./globals.css";

const title = "Coupled Wrist–Wingtip Trajectory Optimization of a Three-Joint Falcon-Inspired Flapping-Wing Mechanism";
const description = "Reference-point-corrected cross-view falcon kinematics, coupled wrist–wingtip mechanism optimization, replay diagnostics, the periodic-L6 extension, code, and source data.";

export const metadata: Metadata = {
  metadataBase: new URL("https://yihaodong12.github.io/Falcon-Mechanism-Supplementary/"),
  title,
  description,
  icons: { icon: "favicon.svg" },
  openGraph: { title, description, images: [{ url: "og.png", width: 1200, height: 630 }] },
  twitter: { card: "summary_large_image", title, description, images: ["og.png"] },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body className="nature-type">{children}</body></html>;
}
