import { useRef, useState } from 'react'
import { Download, Expand, ExternalLink, Minimize2 } from 'lucide-react'

export default function PdfViewer({ src, title, heading = 'Lecture slides' }) {
  const frameRef = useRef(null)
  const [loaded, setLoaded] = useState(false)
  const [fullscreen, setFullscreen] = useState(false)

  async function toggleFullscreen() {
    const node = frameRef.current
    if (!node) return

    try {
      if (!document.fullscreenElement) {
        await node.requestFullscreen()
        setFullscreen(true)
      } else {
        await document.exitFullscreen()
        setFullscreen(false)
      }
    } catch {
      window.open(src, '_blank', 'noopener,noreferrer')
    }
  }

  return (
    <section className="surface-card overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-navy/10 px-4 py-3">
        <h2 className="font-heading text-lg font-bold text-navy">{heading}</h2>
        <div className="flex flex-wrap gap-2">
          <a href={src} download className="btn-ghost !px-3 !py-2 text-xs">
            <Download size={15} />
            Download
          </a>
          <a href={src} target="_blank" rel="noreferrer" className="btn-ghost !px-3 !py-2 text-xs">
            <ExternalLink size={15} />
            Open
          </a>
          <button type="button" onClick={toggleFullscreen} className="btn-navy !px-3 !py-2 text-xs">
            {fullscreen ? <Minimize2 size={15} /> : <Expand size={15} />}
            Fullscreen
          </button>
        </div>
      </div>

      <div ref={frameRef} className="relative bg-navy/5">
        {!loaded && (
          <p className="absolute inset-0 grid place-items-center text-sm text-muted">Loading PDF…</p>
        )}
        <iframe
          title={title}
          src={`${src}#toolbar=1&navpanes=0&view=FitH`}
          className="h-[70vh] min-h-[420px] w-full bg-white"
          loading="lazy"
          onLoad={() => setLoaded(true)}
        />
      </div>
      <p className="px-4 py-3 text-xs text-muted">
        The browser’s built-in PDF viewer is used so slides load only when this page opens. On some
        phones, use Open if the preview is limited.
      </p>
    </section>
  )
}
