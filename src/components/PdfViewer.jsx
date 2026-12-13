import { useEffect, useRef, useState } from 'react'
import { Download, Expand, ExternalLink, Minimize2 } from 'lucide-react'

export default function PdfViewer({ id, src, title, heading = 'Lecture slides' }) {
  const frameRef = useRef(null)
  const [loaded, setLoaded] = useState(false)
  const [fullscreen, setFullscreen] = useState(false)

  useEffect(() => {
    setLoaded(false)
  }, [src])

  useEffect(() => {
    const handleFullscreenChange = () => {
      setFullscreen(document.fullscreenElement === frameRef.current)
    }
    document.addEventListener('fullscreenchange', handleFullscreenChange)
    return () => document.removeEventListener('fullscreenchange', handleFullscreenChange)
  }, [])

  async function toggleFullscreen() {
    const node = frameRef.current
    if (!node) return

    try {
      if (!document.fullscreenElement) {
        await node.requestFullscreen()
      } else {
        await document.exitFullscreen()
      }
    } catch {
      window.open(src, '_blank', 'noopener,noreferrer')
    }
  }

  return (
    <section id={id} className="surface-card scroll-mt-20 overflow-hidden">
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
            {fullscreen ? 'Exit' : 'Fullscreen'}
          </button>
        </div>
      </div>

      <div ref={frameRef} className="relative bg-navy/5">
        {!loaded && (
          <p className="absolute inset-0 grid place-items-center text-sm text-muted">Loading PDF…</p>
        )}
        <iframe
          key={src}
          title={title}
          src={`${src}#toolbar=1&navpanes=0&view=FitH`}
          className={fullscreen ? 'h-full w-full bg-white' : 'h-[70vh] min-h-[420px] w-full bg-white'}
          loading="lazy"
          onLoad={() => setLoaded(true)}
        />
      </div>
      <p className="px-4 py-3 text-xs text-muted">
        Slides load on demand using your browser&rsquo;s built-in PDF viewer. On phones, tap Open if
        the inline preview is limited.
      </p>
    </section>
  )
}
