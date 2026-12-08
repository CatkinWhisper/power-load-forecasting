import { Layout, Menu, Typography } from 'antd'
import { BrowserRouter, Link, Route, Routes, useLocation } from 'react-router-dom'
import Comparison from './pages/Comparison'
import Experiments from './pages/Experiments'
import Forecast from './pages/Forecast'
import Overview from './pages/Overview'

const { Header, Content } = Layout

const items = [
  { key: '/', label: <Link to="/">数据概览</Link> },
  { key: '/forecast', label: <Link to="/forecast">预测演示</Link> },
  { key: '/comparison', label: <Link to="/comparison">模型对比</Link> },
  { key: '/experiments', label: <Link to="/experiments">实验记录</Link> },
]

function Shell() {
  const location = useLocation()
  return (
    <Layout style={{ minHeight: '100vh' }}>
      <Header style={{ display: 'flex', alignItems: 'center', gap: 32 }}>
        <Typography.Title level={4} style={{ color: '#fff', margin: 0 }}>
          区域短期电力负荷预测系统
        </Typography.Title>
        <Menu
          theme="dark"
          mode="horizontal"
          selectedKeys={[location.pathname]}
          items={items}
          style={{ flex: 1, minWidth: 0 }}
        />
      </Header>
      <Content style={{ padding: 24 }}>
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/forecast" element={<Forecast />} />
          <Route path="/comparison" element={<Comparison />} />
          <Route path="/experiments" element={<Experiments />} />
        </Routes>
      </Content>
    </Layout>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <Shell />
    </BrowserRouter>
  )
}
