import "./globals.css";

export const metadata = {
  title: "Gym Face Check-in",
  description: "Offline-first gym face detection and local recognition demo",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
