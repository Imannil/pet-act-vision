import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "PetActVision — Pet Activity Recognition",
  description: "Upload a pet video to detect activity: sleeping, eating, walking, running, playing, scratching, grooming.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased min-h-screen bg-slate-900 text-slate-100">
        {children}
      </body>
    </html>
  );
}
