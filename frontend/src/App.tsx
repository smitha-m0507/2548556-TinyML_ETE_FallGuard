import { Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { Overview } from './pages/Overview'
import { SensorMonitoring } from './pages/SensorMonitoring'
import { CameraMonitoring } from './pages/CameraMonitoring'
import { DetectionHistory } from './pages/DetectionHistory'
import { ModelInformation } from './pages/ModelInformation'
import { Settings } from './pages/Settings'
import { CombinedMonitoring } from './pages/CombinedMonitoring'

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Navigate to="/overview" replace />} />
        <Route path="/overview" element={<Overview />} />
        <Route path="/sensor" element={<SensorMonitoring />} />
        <Route path="/camera" element={<CameraMonitoring />} />
        <Route path="/combined" element={<CombinedMonitoring />} />
        <Route path="/history" element={<DetectionHistory />} />
        <Route path="/model" element={<ModelInformation />} />
        <Route path="/settings" element={<Settings />} />
        <Route path="*" element={<Navigate to="/overview" replace />} />
      </Route>
    </Routes>
  )
}
