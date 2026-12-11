import { BrowserRouter as Router, Route, Routes } from 'react-router-dom'
import Navbar from './components/Navbar'
import Footer from './components/Footer'
import Home from './pages/Home'
import Lectures from './pages/Lectures'
import Lecture from './pages/Lecture'
import Quizzes from './pages/Quizzes'
import NotFound from './pages/NotFound'

function App() {
  const rawBase = import.meta.env.BASE_URL
  const basename = rawBase === '/' ? '/' : rawBase.replace(/\/$/, '')

  return (
    <Router basename={basename}>
      <div className="flex min-h-screen flex-col">
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-50 focus:rounded-full focus:bg-white focus:px-4 focus:py-2"
        >
          Skip to content
        </a>
        <Navbar />
        <main id="main" className="flex-1">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/lectures" element={<Lectures />} />
            <Route path="/lectures/:id" element={<Lecture />} />
            <Route path="/quizzes" element={<Quizzes />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
        </main>
        <Footer />
      </div>
    </Router>
  )
}

export default App
