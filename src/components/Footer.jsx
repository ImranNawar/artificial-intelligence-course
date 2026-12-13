import { Link } from 'react-router-dom'
import { course, deliveries, totalStudents } from '../data/course'

export default function Footer() {
  return (
    <footer className="mt-16 border-t border-navy/10 bg-navy text-white">
      <div className="page-shell grid gap-8 py-10 sm:grid-cols-3">
        <div>
          <p className="font-heading text-lg font-bold">{course.title}</p>
          <p className="mt-2 text-sm leading-relaxed text-white/70">
            Lectures, labs, and projects from {deliveries.length} course deliveries. {totalStudents}{' '}
            students trained with NAVTTC, Huawei, and the Prime Minister&rsquo;s Special Initiative
            for Youth.
          </p>
        </div>
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-white/50">Navigate</p>
          <div className="mt-3 flex flex-col gap-2 text-sm">
            <Link to="/" className="text-white/80 hover:text-white">
              Home
            </Link>
            <Link to="/lectures" className="text-white/80 hover:text-white">
              Lectures
            </Link>
            <Link to="/quizzes" className="text-white/80 hover:text-white">
              Quizzes
            </Link>
            <a href={course.repo} className="text-white/80 hover:text-white" target="_blank" rel="noreferrer">
              GitHub repository
            </a>
          </div>
        </div>
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-white/50">License &amp; Use</p>
          <p className="mt-3 text-sm leading-relaxed text-white/70">
            Free for personal learning and self-study. Please credit the repository when sharing or
            reusing the material.
          </p>
        </div>
      </div>
      <div className="border-t border-white/10 py-4 text-center text-xs text-white/55">
        Instructor: {course.instructor}
      </div>
    </footer>
  )
}
