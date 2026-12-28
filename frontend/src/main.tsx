import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import TylerApp from './TylerApp.tsx'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <TylerApp />
  </StrictMode>,
)
