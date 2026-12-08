import { Alert, Card, Col, DatePicker, Row, Spin, Statistic, Typography } from 'antd'
import dayjs from 'dayjs'
import type { Dayjs } from 'dayjs'
import { useEffect, useState } from 'react'
import { fetchSeries, fetchStatistics } from '../api/client'
import type { OverviewStats, SeriesPoint } from '../types'
import LoadChart from '../components/LoadChart'

const { RangePicker } = DatePicker

export default function Overview() {
  const [stats, setStats] = useState<OverviewStats | null>(null)
  const [series, setSeries] = useState<SeriesPoint[]>([])
  const [range, setRange] = useState<[Dayjs, Dayjs]>([
    dayjs('2018-01-01'),
    dayjs('2018-01-14'),
  ])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    fetchStatistics()
      .then(setStats)
      .catch((e) => setError(e?.response?.data?.detail ?? e?.message ?? '概览统计加载失败'))
  }, [])

  useEffect(() => {
    setLoading(true)
    setError('')
    fetchSeries(range[0].format('YYYY-MM-DD'), range[1].format('YYYY-MM-DD 23:59'))
      .then(setSeries)
      .catch((e) => {
        setSeries([])
        setError(e?.response?.data?.detail ?? e?.message ?? '负荷序列加载失败')
      })
      .finally(() => setLoading(false))
  }, [range])

  const holidayHours = series.filter((p) => p.is_holiday === 1).length
  const anomalyHours = series.filter((p) => p.is_anomaly === 1).length

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      {error && <Alert type="error" title={error} showIcon />}

      <Row gutter={16}>
        <Col span={3}><Card><Statistic title="记录数" value={stats?.rows ?? 0} /></Card></Col>
        <Col span={3}><Card><Statistic title="平均负荷 (MW)" value={stats?.mean ?? 0} precision={0} /></Card></Col>
        <Col span={3}><Card><Statistic title="最大负荷 (MW)" value={stats?.max ?? 0} precision={0} /></Card></Col>
        <Col span={3}><Card><Statistic title="最小负荷 (MW)" value={stats?.min ?? 0} precision={0} /></Card></Col>
        <Col span={3}><Card><Statistic title="缺失率 (%)" value={stats?.missing_ratio ?? 0} precision={3} /></Card></Col>
        <Col span={3}><Card><Statistic title="异常率 (%)" value={stats?.anomaly_ratio ?? 0} precision={3} /></Card></Col>
        <Col span={3}><Card><Statistic title="节假日小时数" value={holidayHours} /></Card></Col>
        <Col span={3}><Card><Statistic title="异常小时数" value={anomalyHours} /></Card></Col>
      </Row>

      <Card
        title="负荷曲线"
        extra={
          <RangePicker
            value={range}
            onChange={(v) => v && v[0] && v[1] && setRange([v[0], v[1]])}
          />
        }
      >
        <Spin spinning={loading}>
          <LoadChart
            xData={series.map((p) => p.timestamp.slice(5, 16))}
            series={[{ name: '负荷 (MW)', data: series.map((p) => p.load) }]}
            anomalies={series.map((p) => (p.is_anomaly === 1 ? p.load : null))}
            yName="MW"
          />
        </Spin>
        <Typography.Text type="secondary">
          图例中的红色散点表示异常负荷小时；节假日与异常小时数按当前所选区间统计。
        </Typography.Text>
      </Card>
    </div>
  )
}
