import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, Search, X } from 'lucide-react'
import { lectures, modules, readyCount, upcomingCount, isReady } from '../data/course'

function ContentBadges({ lecture }) {
  const badges = []
  if (lecture.slides.length > 0) badges.push(`Slides${lecture.slides.length > 1 ? ` ×${lecture.slides.length}` : ''}`)
  if (lecture.task) badges.push('Task')
  if (lecture.labs.length > 0) badges.push(`Labs ×${lecture.labs.length}`)
  if (lecture.practice.length > 0) badges.push(`Practice ×${lecture.practice.length}`)
  if (lecture.projects.length > 0) badges.push(`Projects ×${lecture.projects.length}`)
  if (badges.length === 0) return null

  return (
    <p className="mt-3 flex flex-wrap gap-1.5">
      {badges.map((badge) => (
        <span key={badge} className="rounded-full bg-navy/5 px-2.5 py-0.5 text-[11px] font-semibold text-muted">
          {badge}
        </span>
      ))}
    </p>
  )
}

export default function Lectures() {
  const [query, setQuery] = useState('')

  useEffect(() => {
    document.title = 'Lectures | Artificial Intelligence Course'
  }, [])

  const normalized = query.trim().toLowerCase()

  const filteredModules = modules
    .map((module) => {
      const items = module.lectureIds
        .map((id) => lectures.find((lecture) => lecture.id === id))
        .filter(Boolean)
        .filter((lecture) => {
          if (!normalized) return true
          return (
            lecture.id.includes(normalized) ||
            lecture.title.toLowerCase().includes(normalized) ||
            lecture.summary.toLowerCase().includes(normalized) ||
            module.title.toLowerCase().includes(normalized)
          )
        })
      return { ...module, items }
    })
    .filter((module) => module.items.length > 0)

  const matchCount = filteredModules.reduce((sum, module) => sum + module.items.length, 0)

  return (
    <div className="page-shell py-12">
      <p className="section-kicker">Syllabus</p>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="section-heading">Lectures</h1>
          <p className="mt-4 max-w-2xl text-muted">
            Browse {lectures.length} lectures, from Python fundamentals to agentic AI. {readyCount} are
            ready now and {upcomingCount} are coming soon.
          </p>
        </div>
        <div className="relative w-full sm:w-72">
          <Search
            size={16}
            className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-muted"
          />
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Filter by topic or number..."
            aria-label="Filter lectures"
            className="w-full rounded-full border border-navy/15 bg-white py-2 pl-9 pr-9 text-sm text-navy placeholder:text-muted/70 focus:border-brand focus:outline-none focus:ring-2 focus:ring-brand/20"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery('')}
              aria-label="Clear filter"
              className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-full p-1 text-muted hover:text-navy"
            >
              <X size={14} />
            </button>
          )}
        </div>
      </div>

      {normalized && (
        <p className="mt-4 text-xs font-medium text-muted">
          Showing {matchCount} {matchCount === 1 ? 'lecture' : 'lectures'} for &ldquo;{query.trim()}&rdquo;
        </p>
      )}

      {filteredModules.length === 0 ? (
        <div className="surface-card mt-10 p-8 text-center">
          <p className="font-heading text-lg font-bold text-navy">No matching lectures</p>
          <p className="mt-2 text-sm text-muted">
            Try searching for another keyword such as Python, NumPy, YOLO, or Gemini.
          </p>
          <button type="button" onClick={() => setQuery('')} className="btn-ghost mt-5 text-xs">
            Show all lectures
          </button>
        </div>
      ) : (
        <div className="mt-10 space-y-12">
          {filteredModules.map((module) => (
            <section key={module.id} id={module.id} className="scroll-mt-20">
              <div className="flex items-baseline justify-between gap-3">
                <h2 className="font-heading text-2xl font-bold text-navy">{module.title}</h2>
                <span className="text-xs font-medium text-muted">
                  {module.items.length} {module.items.length === 1 ? 'lecture' : 'lectures'}
                </span>
              </div>
              <div className="mt-4 grid gap-3">
                {module.items.map((lecture) => {
                  const ready = isReady(lecture)
                  const body = (
                    <>
                      <div className="min-w-0">
                        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-muted">
                          Lecture {lecture.id}
                        </p>
                        <h3 className="mt-1 font-heading text-lg font-bold text-navy group-hover:text-brand">
                          {lecture.title}
                        </h3>
                        <p className="mt-1 text-sm text-muted">{lecture.summary}</p>
                        <ContentBadges lecture={lecture} />
                      </div>
                      <div className="flex shrink-0 items-center gap-2">
                        <span
                          className={`rounded-full px-3 py-1 text-xs font-semibold ${
                            ready ? 'bg-brand/10 text-brand' : 'bg-navy/5 text-muted'
                          }`}
                        >
                          {ready ? 'Ready' : 'Coming soon'}
                        </span>
                        {ready && (
                          <ArrowRight
                            size={16}
                            className="hidden text-muted/60 transition-transform group-hover:translate-x-0.5 group-hover:text-brand sm:block"
                          />
                        )}
                      </div>
                    </>
                  )

                  return ready ? (
                    <Link
                      key={lecture.id}
                      to={`/lectures/${lecture.id}`}
                      className="surface-card group flex items-start justify-between gap-4 p-5 transition hover:border-brand/40"
                    >
                      {body}
                    </Link>
                  ) : (
                    <div key={lecture.id} className="surface-card flex items-start justify-between gap-4 p-5 opacity-75">
                      {body}
                    </div>
                  )
                })}
              </div>
            </section>
          ))}
        </div>
      )}
    </div>
  )
}