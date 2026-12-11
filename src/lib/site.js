export const SITE_URL = 'https://imrannawar.github.io/artificial-intelligence-course'
export const GITHUB_REPO = 'https://github.com/ImranNawar/artificial-intelligence-course'

export function asset(path) {
  return `${import.meta.env.BASE_URL}${String(path).replace(/^\//, '')}`
}

export function file(path) {
  return asset(path)
}
