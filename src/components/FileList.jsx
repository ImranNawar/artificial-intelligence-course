import { Download, ExternalLink, FileCode2, Archive, Eye } from 'lucide-react'

function FileRow({ file }) {
  const isImage = file.type === 'Image'
  return (
    <li className="flex items-center justify-between gap-3 py-3">
      <div className="flex min-w-0 items-start gap-3">
        {file.type === 'Bundle' ? (
          <Archive className="mt-0.5 shrink-0 text-brand" size={18} />
        ) : (
          <FileCode2 className="mt-0.5 shrink-0 text-brand" size={18} />
        )}
        <div className="min-w-0">
          <p className="font-medium text-navy">{file.title}</p>
          <p className="truncate text-xs text-muted">
            {file.filename} · {file.type}
            {file.size ? ` · ${file.size}` : ''}
          </p>
        </div>
      </div>
      <div className="flex shrink-0 gap-2">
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
    <li className="flex items-start justify-between gap-3 py-3">
      <div className="flex min-w-0 items-start gap-3">
        <ExternalLink className="mt-0.5 shrink-0 text-brand" size={18} />
        <div className="min-w-0">
          <p className="font-medium text-navy">{link.title}</p>
          {link.note && <p className="text-xs text-muted">{link.note}</p>}
          <p className="truncate text-xs text-muted">{link.url.replace('https://', '')}</p>
        </div>
      </div>
      <a href={link.url} target="_blank" rel="noreferrer" className="btn-ghost shrink-0 !px-3 !py-2 text-xs">
        <ExternalLink size={14} />
        Open
      </a>
    </li>
  )
}

export default function FileList({ title, files }) {
  if (!files || files.length === 0) return null

  return (
    <section className="surface-card p-5">
      <h2 className="font-heading text-lg font-bold text-navy">{title}</h2>
      <ul className="mt-4 divide-y divide-navy/10">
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
