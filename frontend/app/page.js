"use client";
import { useEffect, useRef, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL || (process.env.NODE_ENV === "production" ? "/api" : "http://localhost:8000");
const btn = "rounded-md px-5 py-3 font-bold focus-visible:outline focus-visible:outline-4 focus-visible:outline-[#ffb000]";

export default function Home() {
  const video = useRef(null);
  const latest = useRef(0);
  const [stream, setStream] = useState(null);
  const [preview, setPreview] = useState("");
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (video.current) video.current.srcObject = stream;
    return () => stream?.getTracks().forEach((t) => t.stop());
  }, [stream]);

  async function classify(file) {
    if (!file) return;
    const id = ++latest.current;
    setStream(null); setData(null); setError(""); setBusy(true);
    setPreview(URL.createObjectURL(file));
    try {
      const body = new FormData();
      body.append("file", file, "image.jpg");
      const res = await fetch(`${API}/predict`, { method: "POST", body });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail);
      if (id === latest.current) setData(json);
    } catch (e) {
      if (id === latest.current)
        setError(e instanceof TypeError ? "Can't reach the server. Start the Python back end and try again." : e.message);
    } finally {
      if (id === latest.current) setBusy(false);
    }
  }

  async function openCamera() {
    setError(""); setData(null);
    try {
      setStream(await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } }));
    } catch {
      setError("Camera unavailable. Allow camera access, or upload a picture instead.");
    }
  }

  function capture() {
    const v = video.current;
    if (!v.videoWidth) return;
    const c = document.createElement("canvas");
    c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    c.toBlob(classify, "image/jpeg", 0.92);
  }

  return (
    <main className="mx-auto max-w-xl px-4 py-10">
      <h1 className="text-4xl font-bold">What is in this picture?</h1>
      <p className="mt-2">Upload an image or scan one with your camera.</p>

      <div className="finder mt-6 flex aspect-square items-center justify-center p-4 text-white"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => { e.preventDefault(); classify(e.dataTransfer.files[0]); }}>
        {stream ? <video ref={video} autoPlay playsInline muted className="max-h-full max-w-full" />
          : preview ? <img src={preview} alt="Selected" className="max-h-full max-w-full object-contain" />
          : <p>Drop an image here</p>}
      </div>

      <div className="mt-4 flex flex-wrap gap-3">
        <label className={`${btn} cursor-pointer bg-[#14283c] text-white focus-within:outline focus-within:outline-4 focus-within:outline-[#ffb000]`}>
          Upload image
          <input type="file" accept="image/*" className="sr-only"
            onChange={(e) => { classify(e.target.files[0]); e.target.value = ""; }} />
        </label>
        {stream
          ? <button onClick={capture} className={`${btn} bg-[#ffb000]`}>Capture</button>
          : <button onClick={openCamera} className={`${btn} border-2 border-[#14283c]`}>Scan with camera</button>}
      </div>

      <section className="mt-6" aria-live="polite">
        {busy && <p>Identifying…</p>}
        {error && <p className="font-bold text-red-700">{error}</p>}
        {data && (
          <>
            <h2 className="text-2xl font-bold capitalize">
              {data.sure ? data.results[0].label : "Not sure what this is"}
            </h2>
            {data.results.map((r) => (
              <div key={r.label} className="mt-3">
                <div className="flex justify-between capitalize">
                  <span>{r.label}</span><span>{(r.confidence * 100).toFixed(1)}%</span>
                </div>
                <div className="h-2 bg-white">
                  <div className="h-2 bg-[#14283c]" style={{ width: `${r.confidence * 100}%` }} />
                </div>
              </div>
            ))}
          </>
        )}
      </section>
    </main>
  );
}
