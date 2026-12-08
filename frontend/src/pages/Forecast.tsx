import { Alert, Card, DatePicker, Descriptions, Segmented, Spin } from 'antd'
import dayjs from 'dayjs'
import type { Dayjs } from 'dayjs'
import { useEffect, useMemo, useState } from 'react'
import { fetchForecast } from '../api/client'
import type { ForecastPoint, Metrics } from '../types'
import LoadChart from '../components/LoadChart'

const MODELS = [
  { label: 'LSTM', value: 'lstm' },
  { label: 'XGBoost', value: 'xgb' },
  { label: 'Prophet', value: 'prophet' },
]

export default function Forecast() {
  const [date, setDate] = useState<Dayjs>(dayjs('2018-03-15'))
  const [model, setModel] = useState('lstm')
  const [points, setPoints] = useState<ForecastPoint[]>([])
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    setLoading(true)
    setError('')
    fetchForecast(date.format('YYYY-MM-DD'), model)
      .then((r) => {
        setPoints(r.points)
        setMetrics(r.metrics)
      })
      .catch((e) => {
        setPoints([])
        setMetrics(null)
        setError(e?.response?.data?.detail ?? e?.message ?? '预测结果加载失败')
      })
      .finally(() => setLoading(false))
  }, [date, model])

  const daily = useMemo(() => {
    if (points.length === 0) return null
    const absErrors = points.map((p) => Math.abs(p.y_true - p.y_pred))
    const mae = absErrors.reduce((sum, v) => sum + v, 0) / points.length
    const mapeValues = points
      .filter((p) => p.y_true !== 0)
      .map((p) => Math.abs((p.y_true - p.y_pred) / p.y_true))
    const mape = mapeValues.length
      ? (mapeValues.reduce((sum, v) => sum + v, 0) / mapeValues.length) * 100
      : null
    return { mae, mape }
  }, [points])

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      <Card>
        <div style={{ display: 'flex', gap: 16, alignItems: 'center' }}>
          <DatePicker
            value={date}
            allowClear={false}
            disabledDate={(d) => d.isAfter(dayjs('2018-08-02')) || d.isBefore(dayjs('2018-01-01'))}
            onChange={(v) => v && setDate(v)}
          />
          <Segmented options={MODELS} value={model} onChange={(v) => setModel(v as string)} />
        </div>
      </Card>

      {error && <Alert type="error" title={error} showIcon />}

      <Card title={`${date.format('YYYY-MM-DD')} 预测结果`}>
        <Spin spinning={loading}>
          <LoadChart
            xData={points.map((p) => `${p.hour}:00`)}
            yName="MW"
            series={[
              { name: '真实值', data: points.map((p) => p.y_true), color: '#1677ff' },
              { name: '预测值', data: points.map((p) => p.y_pred), color: '#fa8c16' },
            ]}
          />
        </Spin>
        {(daily || metrics) && (
          <Descriptions
            size="small"
            column={3}
            style={{ marginTop: 16 }}
            items={[
              ...(daily
                ? [
                    {
                      key: 'daily-mae',
                      label: '当日 MAE',
                      children: `${daily.mae.toFixed(2)} MW`,
                    },
                    {
                      key: 'daily-mape',
                      label: '当日 MAPE',
                      children: daily.mape != null ? `${daily.mape.toFixed(2)} %` : '—',
                    },
                  ]
                : []),
              ...(metrics
                ? [
                    {
                      key: 'test-mae',
                      label: '测试期 MAE',
                      children: `${metrics.mae.toFixed(2)} MW`,
                    },
                    {
                      key: 'test-rmse',
                      label: '测试期 RMSE',
                      children: `${metrics.rmse.toFixed(2)} MW`,
                    },
                    {
                      key: 'test-mape',
                      label: '测试期 MAPE',
                      children: `${metrics.mape.toFixed(2)} %`,
                    },
                  ]
                : []),
            ]}
          />
        )}
      </Card>
    </div>
  )
}
