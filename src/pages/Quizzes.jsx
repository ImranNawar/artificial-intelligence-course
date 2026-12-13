import { useEffect, useState } from 'react'
import { quizzes } from '../data/course'
import PdfViewer from '../components/PdfViewer'

export default function Quizzes() {
  const [active, setActive] = useState(0)
  const quiz = quizzes[active]

  useEffect(() => {
    document.title = 'Quizzes | Artificial Intelligence Course'
  }, [])

  return (
    <div className="page-shell py-12">
      <p className="section-kicker">Assessment</p>
      <h1 className="section-heading">Quizzes</h1>
      <p className="mt-4 max-w-2xl text-muted">
        Course quizzes and the mid-term paper. Select one below to preview it in the browser or
        download the PDF.
      </p>

      <div className="mt-8 space-y-5">
        <div className="flex flex-wrap items-center gap-2" role="tablist" aria-label="Course quizzes">
          {quizzes.map((item, index) => (
            <button
              key={item.id}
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
              {item.title}
            </button>
          ))}
        </div>

        <PdfViewer src={quiz.url} title={quiz.title} heading={quiz.title} />
      </div>
    </div>
  )
}