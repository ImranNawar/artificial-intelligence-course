import { useEffect, useState } from 'react'
import PdfViewer from './PdfViewer'

export default function SlidesViewer({ slides, title }) {
  const [active, setActive] = useState(0)

  useEffect(() => {
    setActive(0)
  }, [slides])

  if (slides.length === 0) return null

  return (
    <div className="space-y-3">
      {slides.length > 1 && (
        <div className="flex flex-wrap gap-2" role="tablist" aria-label="Slide parts">
          {slides.map((slide, index) => (
            <button
              key={slide.label}
              type="button"
              role="tab"
              aria-selected={index === active}
              onClick={() => setActive(index)}
              className={`rounded-full px-4 py-1.5 text-sm font-semibold transition-colors ${
                index === active
                  ? 'bg-navy text-white'
                  : 'border border-navy/15 bg-white text-navy hover:border-brand hover:text-brand'
              }`}
            >
              {slide.label}
            </button>
          ))}
        </div>
      )}
      <PdfViewer src={slides[active].url} title={`${title} — ${slides[active].label}`} />
    </div>
  )
}