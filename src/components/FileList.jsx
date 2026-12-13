import { Archive, Download, ExternalLink, Eye, FileCode2, FileText, Image as ImageIcon, Video } from 'lucide-react'

function FileIcon({ type }) {
  if (type === 'Bundle') return <Archive className="mt-0.5 shrink-0 text-brand" size={18} />
  if (type === 'Image') return <ImageIcon className="mt-0.5 shrink-0 text-brand" size={18} />
  if (type === 'CSV' || type === 'Text') return <FileText className="mt-0.5 shrink-0 text-brand" size={18} />
  return <FileCode2 className="mt-0.5 shrink-0 text-brand" size={18} />
}

function FileRow({ file }) {
  const isImage = file.type === 'Image'
  return (
    <li className="flex flex-col gap-3 py-3.5 sm:flex-row sm:items-center sm:justify-between">
      <div className="flex min-w-0 items-start gap-3">
        <FileIcon type={file.type} />
        <div className="min-w-0">
          <p className="font-medium text-navy">{file.title}</p>
          <p className="truncate text-xs text-muted">
            {file.filename} · {file.type}
            {file.size ? ` · ${file.size}` : ''}
          </p>
        </div>
      </div>
      <div className="flex shrink-0 gap-2 pl-7 sm:pl-0">
        {isImage && (
          <a href={file.url} target="_blank" rel="noreferrer" className="btn-ghost !px-3 !py-2 text-xs">
            <Eye size={14} />
            View
          </a>
        )}
        <a href={file.url} download={file.filename} className="btn-ghost !px-3 !py-2 text-xs">
          <Download size={14} />
          Download
        </a>
      </div>
    </li>
  )
}

function LinkRow({ link }) {
  return (
    <li className="flex flex-col gap-3 py-3.5 sm:flex-row sm:items-start sm:justify-between">
      <div className="flex min-w-0 items-start gap-3">
        <ExternalLink className="mt-0.5 shrink-0 text-brand" size={18} />
        <div className="min-w-0">
          <p className="font-medium text-navy">{link.title}</p>
          {link.note && <p className="mt-0.5 text-xs text-muted">{link.note}</p>}
          <p className="mt-0.5 truncate text-xs text-muted/80">{link.url.replace('https://', '')}</p>
        </div>
      </div>
      <div className="flex shrink-0 gap-2 pl-7 sm:pl-0">
        <a
          href={link.url}
          target="_blank"
          rel="noreferrer"
          aria-label={link.recordingUrl ? `Open lab: ${link.title}` : `Open ${link.title}`}
          className="btn-ghost !px-3 !py-2 text-xs"
        >
          <ExternalLink size={14} />
          {link.recordingUrl ? 'Open lab' : 'Open'}
        </a>
        {link.recordingUrl && (
          <a
            href={link.recordingUrl}
            target="_blank"
            rel="noreferrer"
            aria-label={`Watch recording: ${link.title}`}
            className="btn-ghost !px-3 !py-2 text-xs"
          >
            <Video size={14} />
            Recording
          </a>
        )}
      </div>
    </li>
  )
}

export default function FileList({ id, title, files }) {
  if (!files || files.length === 0) return null

  return (
    <section id={id} className="surface-card scroll-mt-20 p-5">
      <h2 className="font-heading text-lg font-bold text-navy">{title}</h2>
      <ul className="mt-3 divide-y divide-navy/10">
        {files.map((file) =>
          file.kind === 'link' ? (
            <LinkRow key={file.url} link={file} />
          ) : (
            <FileRow key={file.filename + (file.url || '')} file={file} />
          )
        )}
      </ul>
    </section>
  )
}
