
import { useEffect, useMemo, useState } from 'react'
import {
  Activity, Bell, CarFront, ChevronDown, CircleDot, Clock3,
  LayoutDashboard, MapPin, Radio, RefreshCw, Search,
  Settings, ShieldCheck, Users, Wifi, WifiOff, Zap,
  Bike, Eye, ArrowUpRight, Menu, X
} from 'lucide-react'
import {
  Area, AreaChart, CartesianGrid, Pie, PieChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis, Cell
} from 'recharts'

const API = 'http://localhost:8000'
const WS = 'ws://localhost:8000/ws/events'
const COLORS = ['#38bdf8', '#a78bfa', '#fbbf24', '#34d399']

const initialStats = {
  frames_processed: 0,
  total_detections: 0,
  unique_tracks: 0,
  class_counts: {},
}

function formatNumber(value) {
  return Number(value || 0).toLocaleString('en-IN')
}

function MetricCard({ title, value, subtitle, icon: Icon, color, loading }) {
  return (
    <div className="metric-card">
      <div className="metric-top">
        <span className="metric-label">{title}</span>
        <div className={`metric-icon ${color}`}><Icon size={19} /></div>
      </div>
      <div className="metric-value">
        {loading ? '—' : formatNumber(value)}
      </div>
      <div className="metric-subtitle">
        <span className="live-dot" /> {subtitle}
      </div>
    </div>
  )
}

function Sidebar({ active, setActive, open, setOpen }) {
  const items = [
    { label: 'Overview', icon: LayoutDashboard },
    { label: 'Live Monitoring', icon: Radio },
    { label: 'Vehicle Analytics', icon: CarFront },
    { label: 'Detection Events', icon: Eye },
  ]

  return (
    <>
      {open && <div className="mobile-overlay" onClick={() => setOpen(false)} />}
      <aside className={`sidebar ${open ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-symbol"><Activity size={23} /></div>
          <div>
            <div className="brand-name">VISION<span>TRACK</span></div>
            <div className="brand-caption">INTELLIGENCE PLATFORM</div>
          </div>
          <button className="mobile-close" onClick={() => setOpen(false)}><X size={19}/></button>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <div className="workspace-select">
          <div className="workspace-avatar">VT</div>
          <div className="workspace-text">
            <strong>Traffic Operations</strong>
            <span>Primary workspace</span>
          </div>
          <ChevronDown size={15} />
        </div>

        <div className="nav-label">PLATFORM</div>
        <nav className="nav-list">
          {items.map(({ label, icon: Icon }) => (
            <button
              key={label}
              className={`nav-item ${active === label ? 'active' : ''}`}
              onClick={() => { setActive(label); setOpen(false) }}
            >
              <Icon size={18} />
              <span>{label}</span>
              {label === 'Live Monitoring' && <span className="nav-live" />}
            </button>
          ))}
        </nav>

        <div className="nav-label system-label">SYSTEM</div>
        <button className="nav-item">
          <Settings size={18}/><span>Settings</span>
        </button>
        <button className="nav-item">
          <ShieldCheck size={18}/><span>System health</span>
        </button>

        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-card-heading">
              <span className="live-dot"/> SYSTEM STATUS
              <span className="system-operational">ONLINE</span>
            </div>
            <div className="system-card-text">DeepStream inference engine</div>
            <div className="system-progress"><span /></div>
            <div className="system-card-foot">
              <span>GPU pipeline</span><strong>Connected</strong>
            </div>
          </div>
          <div className="profile">
            <div className="profile-avatar">VT</div>
            <div className="profile-info">
              <strong>VisionTrack Admin</strong>
              <span>Administrator</span>
            </div>
            <Settings size={17} className="profile-settings"/>
          </div>
        </div>
      </aside>
    </>
  )
}

function App() {
  const [active, setActive] = useState('Overview')
  const [mobileOpen, setMobileOpen] = useState(false)
  const [stats, setStats] = useState(initialStats)
  const [detections, setDetections] = useState([])
  const [latestFrame, setLatestFrame] = useState(null)
  const [history, setHistory] = useState([])
  const [connected, setConnected] = useState(false)
  const [loading, setLoading] = useState(true)
  const [lastUpdated, setLastUpdated] = useState(null)
  const [search, setSearch] = useState('')

  async function loadData() {
    try {
      const [statsResponse, eventsResponse] = await Promise.all([
        fetch(`${API}/api/stats`),
        fetch(`${API}/api/detections?limit=12`),
      ])

      if (!statsResponse.ok || !eventsResponse.ok) {
        throw new Error('API request failed')
      }

      const nextStats = await statsResponse.json()
      const nextEvents = await eventsResponse.json()

      setStats(nextStats)
      setLatestFrame(nextStats.latest_frame || null)
      setDetections(nextEvents.detections || [])
      setHistory(previous => {
        const point = {
          time: new Date().toLocaleTimeString('en-IN', {
            hour: '2-digit', minute: '2-digit', second: '2-digit'
          }),
          detections: nextStats.total_detections || 0,
        }
        return [...previous.slice(-19), point]
      })
      setLastUpdated(new Date())
      setLoading(false)
    } catch (error) {
      setLoading(false)
      setConnected(false)
    }
  }

  useEffect(() => {
    loadData()
    const interval = setInterval(loadData, 3000)

    let socket
    let reconnectTimer
    let stopped = false

    function connectSocket() {
      if (stopped) return
      socket = new WebSocket(WS)

      socket.onopen = () => setConnected(true)
      socket.onclose = () => {
        setConnected(false)
        if (!stopped) reconnectTimer = setTimeout(connectSocket, 3000)
      }
      socket.onerror = () => setConnected(false)
      socket.onmessage = event => {
        try {
          const message = JSON.parse(event.data)
          if (message.type === 'detection_update') {
            if (message.stats) setStats(message.stats)
            if (message.frame) setLatestFrame(message.frame)
            loadData()
          }
        } catch {
          // Ignore invalid WebSocket messages.
        }
      }
    }

    connectSocket()

    return () => {
      stopped = true
      clearInterval(interval)
      clearTimeout(reconnectTimer)
      if (socket) socket.close()
    }
  }, [])

  const classData = useMemo(() => {
    const counts = stats.class_counts || {}
    return Object.entries(counts).map(([name, value]) => ({
      name: name.charAt(0).toUpperCase() + name.slice(1),
      value,
    }))
  }, [stats.class_counts])

  const filteredDetections = detections.filter(item =>
    `${item.class} ${item.track_id} ${item.source_id}`
      .toLowerCase().includes(search.toLowerCase())
  )

  const carCount = stats.class_counts?.car || 0
  const personCount = stats.class_counts?.person || 0
  const bicycleCount = stats.class_counts?.bicycle || 0

  return (
    <div className="app-shell">
      <Sidebar
        active={active}
        setActive={setActive}
        open={mobileOpen}
        setOpen={setMobileOpen}
      />

      <main className="main-content">
        <header className="topbar">
          <div className="topbar-left">
            <button className="mobile-menu" onClick={() => setMobileOpen(true)}>
              <Menu size={21}/>
            </button>
            <div>
              <div className="breadcrumb">Workspace <span>/</span> Command Center</div>
              <h1>{active}</h1>
            </div>
          </div>
          <div className="topbar-right">
            <div className={`connection-pill ${connected ? 'connected' : ''}`}>
              <span className="live-dot"/>
              {connected ? 'LIVE CONNECTION' : 'CONNECTING'}
            </div>
            <button className="icon-button" title="Notifications"><Bell size={18}/><i/></button>
            <div className="topbar-divider"/>
            <div className="topbar-date">
              <Clock3 size={15}/>
              {new Date().toLocaleDateString('en-IN', {
                day: '2-digit', month: 'short', year: 'numeric'
              })}
            </div>
          </div>
        </header>

        <div className="page-content">
          <section className="welcome-row">
            <div>
              <div className="eyebrow"><span/> INTELLIGENT TRAFFIC SURVEILLANCE</div>
              <h2>Traffic intelligence, <span>at a glance.</span></h2>
              <p>Monitor detections, track objects and understand traffic activity in real time.</p>
            </div>
            <button className="refresh-button" onClick={loadData}>
              <RefreshCw size={15}/> Refresh data
            </button>
          </section>

          <section className="metrics-grid">
            <MetricCard title="Total detections" value={stats.total_detections} subtitle="Objects detected" icon={Eye} color="blue" loading={loading}/>
            <MetricCard title="Vehicles detected" value={carCount + bicycleCount} subtitle="Cars and bicycles" icon={CarFront} color="purple" loading={loading}/>
            <MetricCard title="Unique tracked IDs" value={stats.unique_tracks} subtitle="Distinct tracker IDs" icon={CircleDot} color="green" loading={loading}/>
            <MetricCard title="Frames processed" value={stats.frames_processed} subtitle="Frames analyzed" icon={Zap} color="orange" loading={loading}/>
          </section>

          <section className="panel" style={{ marginBottom: 24, overflow: 'hidden' }}>
            <div className="panel-heading" style={{ padding: '20px 22px' }}>
              <div>
                <h3>Live Traffic Camera</h3>
                <p>Real-time video from NVIDIA DeepStream</p>
              </div>
              <span className="chart-live"><span/> LIVE FEED</span>
            </div>
            <div style={{
              background: '#050b14',
              padding: 12,
              width: '100%',
              boxSizing: 'border-box'
            }}>
              <div style={{
                position: 'relative',
                width: '100%',
                aspectRatio: '16 / 9',
                overflow: 'hidden'
              }}>
                <img
                  src={`${API}/api/video/stream`}
                  alt="Live traffic camera feed"
                  style={{
                    position: 'absolute',
                    inset: 0,
                    display: 'block',
                    width: '100%',
                    height: '100%',
                    objectFit: 'contain'
                  }}
                />

                <svg
                  viewBox="0 0 1280 720"
                  preserveAspectRatio="xMidYMid meet"
                  style={{
                    position: 'absolute',
                    inset: 0,
                    width: '100%',
                    height: '100%',
                    pointerEvents: 'none'
                  }}
                >
                  {(latestFrame?.objects || []).map((obj, index) => {
                    const box = obj.bbox
                    if (!box) return null

                    const label = `${obj.class || 'object'} | ID: ${obj.track_id ?? 'N/A'}`
                    const confidence = `${Math.round((obj.confidence || 0) * 100)}%`
                    const labelY = Math.max(24, box.top - 8)

                    return (
                      <g key={`${obj.track_id ?? 'object'}-${index}`}>
                        <rect
                          x={box.left}
                          y={box.top}
                          width={box.width}
                          height={box.height}
                          fill="none"
                          stroke="#22c55e"
                          strokeWidth="3"
                        />
                        <text
                          x={box.left}
                          y={labelY}
                          fill="#ffffff"
                          stroke="#052e16"
                          strokeWidth="4"
                          paintOrder="stroke"
                          fontSize="20"
                          fontWeight="bold"
                        >
                          {`${label} ${confidence}`}
                        </text>
                      </g>
                    )
                  })}
                </svg>
              </div>
            </div>
            <div style={{ padding: '12px 20px', color: '#94a3b8', fontSize: 12 }}>
              Streaming from FastAPI video endpoint
            </div>
          </section>

          <section className="section-heading">
            <div>
              <h3>Analytics overview</h3>
              <p>Detection performance and object classification</p>
            </div>
            <div className="period-chip"><Activity size={14}/> All processed frames</div>
          </section>

          <section className="charts-grid">
            <div className="panel activity-panel">
              <div className="panel-heading">
                <div>
                  <h3>Detection activity</h3>
                  <p>Cumulative detections during this session</p>
                </div>
                <span className="chart-live"><span/> LIVE</span>
              </div>
              <div className="activity-total">
                {formatNumber(stats.total_detections)}
                <span> total detections</span>
              </div>
              <div className="chart-area">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={history}>
                    <defs>
                      <linearGradient id="activityGradient" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="#38bdf8" stopOpacity={0.3}/>
                        <stop offset="95%" stopColor="#38bdf8" stopOpacity={0}/>
                      </linearGradient>
                    </defs>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 5" vertical={false}/>
                    <XAxis dataKey="time" tick={{ fill: '#64748b', fontSize: 10 }} axisLine={false} tickLine={false} minTickGap={35}/>
                    <YAxis tick={{ fill: '#64748b', fontSize: 10 }} axisLine={false} tickLine={false} width={42}/>
                    <Tooltip contentStyle={{ background: '#111c2d', border: '1px solid #26364c', borderRadius: 10, color: '#e2e8f0' }} />
                    <Area type="monotone" dataKey="detections" stroke="#38bdf8" strokeWidth={2.5} fill="url(#activityGradient)" />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
              <div className="chart-foot"><span><i/> Detection volume</span><span>Updates every 3 seconds</span></div>
            </div>

            <div className="panel distribution-panel">
              <div className="panel-heading">
                <div>
                  <h3>Object distribution</h3>
                  <p>Classification breakdown</p>
                </div>
                <div className="chart-menu">•••</div>
              </div>
              <div className="donut-wrap">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie data={classData} dataKey="value" nameKey="name" innerRadius={68} outerRadius={94} paddingAngle={4} stroke="none">
                      {classData.map((entry, index) => (
                        <Cell key={entry.name} fill={COLORS[index % COLORS.length]}/>
                      ))}
                    </Pie>
                    <Tooltip contentStyle={{ background: '#111c2d', border: '1px solid #26364c', borderRadius: 10, color: '#e2e8f0' }}/>
                  </PieChart>
                </ResponsiveContainer>
                <div className="donut-center">
                  <strong>{formatNumber(stats.total_detections)}</strong>
                  <span>DETECTIONS</span>
                </div>
              </div>
              <div className="legend">
                {classData.map((item, index) => (
                  <div className="legend-item" key={item.name}>
                    <span className="legend-dot" style={{ background: COLORS[index % COLORS.length] }}/>
                    <span>{item.name}</span>
                    <strong>{formatNumber(item.value)}</strong>
                  </div>
                ))}
                {classData.length === 0 && <div className="empty-message">Waiting for detection data...</div>}
              </div>
            </div>
          </section>

          <section className="section-heading object-heading">
            <div>
              <h3>Object classification</h3>
              <p>Live class-wise detection totals</p>
            </div>
            <span className="updated-label">
              {lastUpdated ? `Updated ${lastUpdated.toLocaleTimeString()}` : 'Waiting for data'}
            </span>
          </section>

          <section className="class-grid">
            <div className="class-card">
              <div className="class-icon car-class"><CarFront size={20}/></div>
              <div><span>Cars</span><strong>{formatNumber(carCount)}</strong></div>
              <ArrowUpRight size={17} className="class-arrow"/>
            </div>
            <div className="class-card">
              <div className="class-icon person-class"><Users size={20}/></div>
              <div><span>People</span><strong>{formatNumber(personCount)}</strong></div>
              <ArrowUpRight size={17} className="class-arrow"/>
            </div>
            <div className="class-card">
              <div className="class-icon bike-class"><Bike size={20}/></div>
              <div><span>Bicycles</span><strong>{formatNumber(bicycleCount)}</strong></div>
              <ArrowUpRight size={17} className="class-arrow"/>
            </div>
          </section>

          <section className="panel events-panel">
            <div className="panel-heading events-heading">
              <div>
                <h3>Recent detection events</h3>
                <p>Latest objects identified by the inference engine</p>
              </div>
              <div className="events-actions">
                <div className="search-box">
                  <Search size={15}/>
                  <input value={search} onChange={e => setSearch(e.target.value)} placeholder="Search events..."/>
                </div>
                <span className="event-count">{filteredDetections.length} EVENTS</span>
              </div>
            </div>

            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>OBJECT CLASS</th>
                    <th>TRACKING ID</th>
                    <th>CONFIDENCE</th>
                    <th>FRAME</th>
                    <th>CAMERA</th>
                    <th>STATUS</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredDetections.map((item, index) => (
                    <tr key={`${item.frame}-${item.track_id}-${index}`}>
                      <td><span className={`object-tag ${item.class}`}>{item.class}</span></td>
                      <td className="track-id">#{item.track_id ?? '—'}</td>
                      <td>
                        <div className="confidence-cell">
                          <div className="confidence-track"><span style={{ width: `${Math.max(0, Math.min(100, (item.confidence || 0) * 100))}%` }}/></div>
                          {((item.confidence || 0) * 100).toFixed(1)}%
                        </div>
                      </td>
                      <td className="muted-cell">#{item.frame}</td>
                      <td className="muted-cell">Source {item.source_id}</td>
                      <td><span className="status-tag"><i/> Detected</span></td>
                    </tr>
                  ))}
                  {filteredDetections.length === 0 && (
                    <tr><td colSpan="6" className="empty-table">No detection events found.</td></tr>
                  )}
                </tbody>
              </table>
            </div>
            <div className="table-footer">
              <span>Showing the latest {filteredDetections.length} events</span>
              <span><span className="live-dot"/> Auto-refresh enabled</span>
            </div>
          </section>

          <footer className="footer">
            <span>VISIONTRACK AI <i/> TRAFFIC INTELLIGENCE PLATFORM</span>
            <span>Powered by NVIDIA DeepStream &amp; FastAPI</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
