import ReactECharts from 'echarts-for-react'
import { Alert, Card, Col, Row, Table } from 'antd'
import { useEffect, useState } from 'react'
import { fetchHourly, fetchMetrics } from '../api/client'
import type { HourlyRow, MetricRow } from '../types'

const COLUMNS = [
  { title: '模型', dataIndex: 'model' },
  { title: 'MAE (MW)', dataIndex: 'mae', render: (v: number) => v.toFixed(2) },
  { title: 'RMSE (MW)', dataIndex: 'rmse', render: (v: number) => v.toFixed(2) },
  { title: 'MAPE (%)', dataIndex: 'mape', render: (v: number) => v.toFixed(2) },
]

const E1_MODELS = new Set(['XGBoost', 'LSTM', 'Prophet'])

export default function Comparison() {
  const [metrics, setMetrics] = useState<MetricRow[]>([])
  const [hourly, setHourly] = useState<HourlyRow[]>([])
  const [error, setError] = useState('')

  useEffect(() => {
    fetchMetrics()
      .then(setMetrics)
      .catch((e) => setError(e?.response?.data?.detail ?? e?.message ?? '模型指标加载失败'))
    fetchHourly()
      .then(setHourly)
      .catch((e) => setError(e?.response?.data?.detail ?? e?.message ?? '分时段误差加载失败'))
  }, [])

  const e1Metrics = metrics.filter((m) => E1_MODELS.has(m.model))
  const e1Hourly = hourly.filter((h) => E1_MODELS.has(h.model))

  const barOption = {
    tooltip: { trigger: 'axis' },
    legend: { top: 0 },
    grid: { left: 60, right: 24, top: 40, bottom: 40 },
    xAxis: { type: 'category', data: e1Metrics.map((m) => m.model) },
    yAxis: { type: 'value', name: 'MAPE (%)' },
    series: [
      {
        name: 'MAPE',
        type: 'bar',
        data: e1Metrics.map((m) => Number(m.mape.toFixed(2))),
      },
    ],
  }

  const lineOption = {
    tooltip: { trigger: 'axis' },
    legend: { top: 0 },
    grid: { left: 60, right: 24, top: 40, bottom: 40 },
    xAxis: { type: 'category', data: Array.from({ length: 24 }, (_, i) => `${i}:00`) },
    yAxis: { type: 'value', name: 'MAPE (%)' },
    series: e1Hourly.map((h) => ({
      name: h.model,
      type: 'line',
      showSymbol: false,
      data: h.hourly_mape.map((v) => (Number.isFinite(v) ? Number(v.toFixed(2)) : null)),
    })),
  }

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      {error && <Alert type="error" title={error} showIcon />}

      <Card title="模型精度对比（2018 测试期）">
        <Table rowKey="model" columns={COLUMNS} dataSource={e1Metrics} pagination={false} />
      </Card>
      <Row gutter={16}>
        <Col span={10}>
          <Card title="MAPE 对比">
            <ReactECharts option={barOption} style={{ height: 340 }} notMerge />
          </Card>
        </Col>
        <Col span={14}>
          <Card title="分时段误差">
            <ReactECharts option={lineOption} style={{ height: 340 }} notMerge />
          </Card>
        </Col>
      </Row>
    </div>
  )
}
