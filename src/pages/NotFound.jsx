import { useEffect } from 'react'
import { Link } from 'react-router-dom'

export default function NotFound() {
  useEffect(() => {
    document.title = 'Page Not Found | Artificial Intelligence Course'
  }, [])

  return (
    <div className="page-shell py-24 text-center">
      <p className="section-kicker">404</p>
      <h1 className="section-heading">Page not found</h1>
      <p className="mt-4 text-muted">That link does not match a lecture or page on this site.</p>
      <div className="mt-8 flex flex-wrap justify-center gap-3">
        <Link to="/" className="btn-primary">
          Back home
        </Link>
        <Link to="/lectures" className="btn-ghost">
          Browse lectures
        </Link>
      </div>
    </div>
  )
}