import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowLeft, ArrowRight, BookOpen, GraduationCap, MapPin, Pause, Play } from 'lucide-react'
import {
  course,
  readyCount,
  topics,
  deliveries,
  originNote,
  quizzes,
  totalStudents,
} from '../data/course'
import { asset } from '../lib/site'

const heroImages = [
  { src: 'images/class_pic.webp', alt: 'Students attending a classroom lesson' },
  { src: 'images/board_pic.webp', alt: 'Handwritten machine-learning equations on a classroom whiteboard' },
]

export default function Home() {
  const [activeImageIndex, setActiveImageIndex] = useState(0)
  const [isPlaying, setIsPlaying] = useState(true)
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(false)
  const activeImage = heroImages[activeImageIndex]

  useEffect(() => {
    document.title = 'Artificial Intelligence Course'
  }, [])

  useEffect(() => {
    const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)')
    const updateMotionPreference = () => setPrefersReducedMotion(motionPreference.matches)

    updateMotionPreference()
    motionPreference.addEventListener('change', updateMotionPreference)
    return () => motionPreference.removeEventListener('change', updateMotionPreference)
  }, [])

  useEffect(() => {
    if (!isPlaying || prefersReducedMotion) return undefined

    const intervalId = window.setInterval(() => {
      setActiveImageIndex((index) => (index + 1) % heroImages.length)
    }, 4000)

    return () => window.clearInterval(intervalId)
  }, [isPlaying, prefersReducedMotion])

  function showPreviousImage() {
    setActiveImageIndex((index) => (index - 1 + heroImages.length) % heroImages.length)
  }

  function showNextImage() {
    setActiveImageIndex((index) => (index + 1) % heroImages.length)
  }

  return (
    <>
      <section className="relative isolate overflow-hidden bg-navy text-white">
        <div className="bg-grid pointer-events-none absolute inset-0" />
        <div className="pointer-events-none absolute -right-36 -top-36 h-96 w-96 rounded-full bg-brand/20 blur-3xl" />
        <div className="page-shell relative grid items-center gap-12 py-12 md:grid-cols-[minmax(0,1.05fr)_minmax(0,0.95fr)] md:gap-12 md:py-14 lg:gap-16 lg:py-16">
          <div className="relative z-10">
            <p className="section-kicker text-ember">Python · AI · ML · DL</p>
            <h1 className="max-w-3xl font-heading text-4xl font-extrabold tracking-tight md:text-5xl lg:text-6xl">
              {course.title} Course
            </h1>
            <p className="mt-5 max-w-2xl text-base leading-relaxed text-white/80 md:text-lg">
              {course.blurb}
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link to="/lectures" className="btn-primary">
                Browse lectures
                <ArrowRight size={16} />
              </Link>
              <a
                href={course.repo}
                className="btn-ghost !border-white/20 !bg-white/10 !text-white hover:!bg-white hover:!text-navy"
                target="_blank"
                rel="noreferrer"
              >
                View on GitHub
              </a>
            </div>
            <dl className="mt-10 grid max-w-lg grid-cols-3 gap-4 border-t border-white/10 pt-6">
              <div>
                <dt className="text-xs text-white/60">Lectures</dt>
                <dd className="mt-0.5 font-heading text-xl font-bold text-white">{readyCount}</dd>
              </div>
              <div>
                <dt className="text-xs text-white/60">Quizzes</dt>
                <dd className="mt-0.5 font-heading text-xl font-bold text-white">{quizzes.length}</dd>
              </div>
              <div>
                <dt className="text-xs text-white/60">Students</dt>
                <dd className="mt-0.5 font-heading text-xl font-bold text-white">{totalStudents}</dd>
              </div>
            </dl>
          </div>

          <figure
            className="relative mx-auto w-full max-w-[31rem] md:ml-auto"
            role="group"
            aria-label="Course photos"
            aria-roledescription="carousel"
          >
            <div
              aria-hidden="true"
              className="pointer-events-none absolute -inset-x-3 inset-y-1 rotate-[-4deg] rounded-[2rem] border border-white/10 bg-white/[0.03] sm:-inset-x-5"
            />
            <div
              aria-hidden="true"
              className="pointer-events-none absolute -inset-3 rounded-[2rem] bg-gradient-to-br from-brand/40 via-transparent to-ember/30 opacity-70 blur-xl"
            />
            <div
              className="relative overflow-hidden rounded-[1.75rem] border border-white/15 bg-white/5 shadow-2xl"
              aria-live="off"
            >
              <img
                key={activeImage.src}
                src={asset(activeImage.src)}
                alt={activeImage.alt}
                width="1250"
                height="800"
                loading="eager"
                decoding="async"
                className="hero-image-enter aspect-[1.45] w-full object-cover object-center"
              />
              <div className="absolute inset-0 bg-gradient-to-t from-navy/80 via-navy/10 to-transparent" />
            </div>
            <div className="mt-4 flex items-center justify-between px-1">
              <div className="flex items-center gap-3">
                <p className="text-xs font-medium tabular-nums text-white/60" aria-live="off">
                  {String(activeImageIndex + 1).padStart(2, '0')} / {String(heroImages.length).padStart(2, '0')}
                </p>
                <div className="flex items-center gap-1.5" aria-label="Choose photo">
                  {heroImages.map((image, index) => (
                    <button
                      key={image.src}
                      type="button"
                      onClick={() => setActiveImageIndex(index)}
                      aria-label={`Show photo ${index + 1}`}
                      aria-current={index === activeImageIndex ? 'true' : undefined}
                      className={`h-1.5 rounded-full transition-all ${
                        index === activeImageIndex ? 'w-5 bg-ember' : 'w-1.5 bg-white/30 hover:bg-white/60'
                      }`}
                    />
                  ))}
                </div>
              </div>
              <div className="flex items-center gap-1.5" role="group" aria-label="Slideshow controls">
                <button
                  type="button"
                  onClick={showPreviousImage}
                  className="rounded-full p-2 text-white/75 transition hover:bg-white/10 hover:text-white"
                  aria-label="Show previous photo"
                >
                  <ArrowLeft size={17} />
                </button>
                <button
                  type="button"
                  onClick={() => setIsPlaying((playing) => !playing)}
                  className="rounded-full p-2 text-white/75 transition hover:bg-white/10 hover:text-white"
                  aria-label={isPlaying ? 'Pause slideshow' : 'Play slideshow'}
                  aria-pressed={!isPlaying}
                >
                  {isPlaying ? <Pause size={16} /> : <Play size={16} />}
                </button>
                <button
                  type="button"
                  onClick={showNextImage}
                  className="rounded-full p-2 text-white/75 transition hover:bg-white/10 hover:text-white"
                  aria-label="Show next photo"
                >
                  <ArrowRight size={17} />
                </button>
              </div>
            </div>
          </figure>
        </div>
      </section>

      <section className="page-shell py-16">
        <p className="section-kicker">How the course evolved</p>
        <h2 className="section-heading">Three deliveries, one growing curriculum</h2>
        <p className="mt-4 max-w-2xl text-muted">
          The course has evolved across three deliveries. Each one refined the material and
          introduced new topics.
        </p>
        <ol className="mt-8 space-y-4">
          {deliveries.map((delivery, index) => (
            <li key={index} className="surface-card p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0">
                  <p className="text-xs font-semibold uppercase tracking-[0.16em] text-ember">
                    Course {index + 1} · {delivery.period}
                  </p>
                  <h3 className="mt-1 font-heading text-xl font-bold text-navy">{delivery.program}</h3>
                  <p className="mt-2 text-sm text-muted">{delivery.note}</p>
                </div>
                <span className="shrink-0 rounded-full bg-brand/10 px-3 py-1 text-xs font-semibold text-brand">
                  {delivery.students} students
                </span>
              </div>
              <div className="mt-4 flex flex-wrap gap-x-6 gap-y-2 border-t border-navy/5 pt-3 text-sm text-muted">
                <span className="inline-flex items-center gap-1.5">
                  <MapPin size={14} className="text-brand" />
                  {delivery.venue}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <GraduationCap size={14} className="text-brand" />
                  {delivery.partner}
                </span>
              </div>
            </li>
          ))}
        </ol>
        <aside className="surface-card relative mt-8 flex w-full gap-4 overflow-hidden border-l-4 border-l-brand p-6 sm:p-7">
          <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-brand/10 text-brand">
            <BookOpen size={21} />
          </span>
          <div>
            <h3 className="font-heading text-lg font-bold text-navy">About these course materials</h3>
            <p className="mt-2 text-sm leading-relaxed text-muted">{originNote}</p>
          </div>
        </aside>
      </section>

      <section className="page-shell pb-16">
        <p className="section-kicker">Curriculum</p>
        <h2 className="section-heading">Topics you will cover</h2>
        <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {topics.map((topic, index) => (
            <Link
              key={topic.title}
              to={`/lectures#${topic.moduleId}`}
              className="surface-card group p-5 transition hover:-translate-y-0.5 hover:border-brand/40"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold uppercase tracking-[0.18em] text-ember">
                  {String(index + 1).padStart(2, '0')}
                </span>
                <ArrowRight
                  size={15}
                  className="text-muted/60 transition-transform group-hover:translate-x-0.5 group-hover:text-brand"
                />
              </div>
              <h3 className="mt-2 font-heading text-lg font-bold text-navy group-hover:text-brand">
                {topic.title}
              </h3>
              <p className="mt-2 text-sm text-muted">{topic.summary}</p>
            </Link>
          ))}
        </div>
      </section>

    </>
  )
}