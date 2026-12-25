import "./globals.css";
export const metadata = { title: "Image Classifier", description: "Upload or scan a picture to identify it" };
export default function RootLayout({ children }) {
  return <html lang="en"><body>{children}</body></html>;
}
