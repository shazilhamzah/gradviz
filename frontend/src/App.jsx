import React, { useState } from 'react'
import TrainingView from './components/TrainingView'
import BugInjector from './components/BugInjector'
import ConfigPanel from './components/ConfigPanel'
import './App.css'

function App() {
  const [session, setSession] = useState(0)
  
  // Forces TrainingView to remount and open fresh WebSocket with new backend state
  const restart = () => setSession(s => s + 1)

  return (
    <div className="app-container">
      <header className="main-header">
        <h1>GradViz <span>Autograd Visualizer</span></h1>
      </header>
      <main className="dashboard">
        <div className="sidebar">
          <ConfigPanel onApply={restart} />
          <BugInjector onReset={restart} />
        </div>
        <div className="content">
          <TrainingView key={session} />
        </div>
      </main>
      <footer>
        Built with Scalar Autograd Engine & D3.js
      </footer>
    </div>
  )
}

export default App
