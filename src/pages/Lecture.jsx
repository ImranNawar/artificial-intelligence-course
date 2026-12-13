import { useEffect } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, ArrowRight, ClipboardList } from 'lucide-react'
import { getLecture, getModuleForLecture, isReady, getAdjacent, downloadableFiles } from '../data/course'
import SlidesViewer from '../components/SlidesViewer'
import PdfViewer from '../components/PdfViewer'
import FileList from '../components/FileList'
import NotFound from './NotFound'

function RunLocally({ lecture }) {
  const files = downloadableFiles(lecture)
  if (files.length === 0) return null

  const hasZip = files.some((file) => file.type === 'Bundle')
  const hasNotebook = files.some((file) => file.type === 'Notebook')
  const hasScript = files.some((file) => file.type === 'Python')

  return (
    <aside className="rounded-2xl border border-dashed border-navy/20 bg-white p-5 text-sm text-muted">
      <p className="font-semibold text-navy">Run the labs locally</p>
      <ol className="mt-2 list-decimal space-y-1.5 pl-5 leading-relaxed">
        {hasZip && (
          <li>
            Download and extract the <code className="inline-code">.zip</code> while keeping its
            folder structure, since notebooks load datasets using relative paths.
          </li>
        )}
        <li>
          Install Python 3 and Jupyter (Anaconda or <code className="inline-code">pip install notebook</code>).
        </li>
        {hasNotebook && (
          <li>
            Open notebooks with <code className="inline-code">jupyter notebook</code> or VS Code.
          </li>
        )}
        {hasScript && (
          <li>
            Run scripts with <code className="inline-code">python filename.py</code>. Use a virtual
            environment and run <code className="inline-code">pip install -r requirements.txt</code>{' '}
            if the bundle includes one.
          </li>
        )}
        {!hasZip && hasNotebook && (
          <li>If a lab includes a data file, keep it in the same folder as the notebook.</li>
        )}
      </ol>
    </aside>
  )
}

export default function Lecture() {
  const { id } = useParams()
  const lecture = getLecture(id)

  useEffect(() => {
    if (lecture) {
      document.title = `Lecture ${lecture.id}: ${lecture.title} | Artificial Intelligence Course`
    }
  }, [lecture])

  if (!lecture) return <NotFound />

  const module = getModuleForLecture(lecture.id)
  const ready = isReady(lecture)
  const { prev, next } = getAdjacent(lecture.id)

  const sections = [
    lecture.slides.length > 0 && { id: 'slides', label: 'Slides' },
    lecture.task && { id: 'task', label: 'Task' },
    lecture.labs.length > 0 && { id: 'labs', label: `Labs (${lecture.labs.length})` },
    lecture.practice.length > 0 && { id: 'practice', label: `Practice (${lecture.practice.length})` },
    lecture.projects.length > 0 && { id: 'projects', label: `Projects (${lecture.projects.length})` },
  ].filter(Boolean)

  return (
    <div className="page-shell py-12">
      <nav className="text-sm text-muted" aria-label="Breadcrumb">
        <Link to="/lectures" className="hover:text-brand">
          Lectures
        </Link>
        {module && (
          <>
            <span> / </span>
            <Link to={`/lectures#${module.id}`} className="hover:text-brand">
              {module.title}
            </Link>
          </>
        )}
      </nav>

      <p className="mt-6 text-xs font-semibold uppercase tracking-[0.18em] text-ember">
        Lecture {lecture.id}
      </p>
      <h1 className="mt-2 max-w-3xl font-heading text-3xl font-bold text-navy md:text-5xl">
        {lecture.title}
      </h1>
      <p className="mt-4 max-w-2xl text-muted">{lecture.summary}</p>

      {ready && sections.length > 1 && (
        <div className="mt-6 flex flex-wrap gap-2" aria-label="Jump to section">
          {sections.map((section) => (
            <a
              key={section.id}
              href={`#${section.id}`}
              className="rounded-full border border-navy/15 bg-white px-3.5 py-1 text-xs font-semibold text-navy transition-colors hover:border-brand hover:text-brand"
            >
              {section.label}
            </a>
          ))}
        </div>
      )}

      <div className="mt-10 space-y-6">
        {ready ? (
          <>
            {lecture.slides.length > 0 && (
              <SlidesViewer id="slides" slides={lecture.slides} title={lecture.title} />
            )}
            {lecture.task && (
              <div id="task" className="scroll-mt-20 space-y-3">
                {!lecture.slides.length && (
                  <p className="flex items-center gap-2 text-sm font-semibold text-navy">
                    <ClipboardList size={16} className="text-ember" />
                    This session is built around the assigned task below.
                  </p>
                )}
                <PdfViewer src={lecture.task.url} title={lecture.task.title} heading={lecture.task.title} />
              </div>
            )}
            <FileList id="labs" title="Labs" files={lecture.labs} />
            <FileList id="practice" title="Practice" files={lecture.practice} />
            <FileList id="projects" title="Projects" files={lecture.projects} />
            <RunLocally lecture={lecture} />
          </>
        ) : (
          <div className="surface-card p-8 text-center">
            <p className="font-heading text-xl font-bold text-navy">Coming soon</p>
            <p className="mt-2 text-sm text-muted">
              Slides and labs for this topic are being prepared and will appear here once uploaded.
            </p>
          </div>
        )}

        <nav className="flex flex-wrap items-center justify-between gap-3 border-t border-navy/10 pt-6 text-sm" aria-label="Lecture navigation">
          {prev ? (
            <Link to={`/lectures/${prev.id}`} className="btn-ghost max-w-full sm:max-w-[48%]">
              <ArrowLeft size={15} className="shrink-0" />
              <span className="truncate">{prev.id} · {prev.title}</span>
            </Link>
          ) : (
            <span />
          )}
          {next ? (
            <Link to={`/lectures/${next.id}`} className="btn-ghost max-w-full sm:max-w-[48%]">
              <span className="truncate">{next.id} · {next.title}</span>
              <ArrowRight size={15} className="shrink-0" />
            </Link>
          ) : (
            <span />
          )}
        </nav>
      </div>
    </div>
  )
}