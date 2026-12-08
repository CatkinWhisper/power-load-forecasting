import ReactECharts from 'echarts-for-react'
import { Alert, Card, Table } from 'antd'
import { useEffect, useState } from 'react'
import { fetchAblation } from '../api/client'
import type { AblationRow } from '../types'

const GROUPS = ['F0', 'F1', 'F2', 'F3']
const GROUP_LABELS: Record<string, string> = {
  F0: 'F0 时间',
  F1: 'F1 +滞后',
  F2: 'F2 +滚动',
  F3: 'F3 +节假日',
}

const COLUMNS = [
  { title: '模型', dataIndex: 'model', render: (v: string) => v.toUpperCase() },
  { title: '特征组', dataIndex: 'feature_group' },
  { title: 'MAE (MW)', dataIndex: 'mae', render: (v: number) => v.toFixed(2) },
  { title: 'RMSE (MW)', dataIndex: 'rmse', render: (v: number) => v.toFixed(2) },
  { title: 'MAPE (%)', dataIndex: 'mape', render: (v: number) => v.toFixed(2) },
]

export default function Experiments() {
  const [rows, setRows] = useState<AblationRow[]>([])
  const [error, setError] = useState('')

  useEffect(() => {
    fetchAblation()
      .then(setRows)
      .catch((e) => setError(e?.response?.data?.detail ?? e?.message ?? '消融结果加载失败'))
  }, [])

  const models = [...new Set(rows.map((r) => r.model))]

  const sortedRows = [...rows].sort(
    (a, b) =>
      a.model.localeCompare(b.model) ||
      GROUPS.indexOf(a.feature_group) - GROUPS.indexOf(b.feature_group),
  )

  const option = {
    tooltip: { trigger: 'axis' },
    legend: { top: 0 },
    grid: { left: 60, right: 24, top: 40, bottom: 40 },
    xAxis: { type: 'category', data: GROUPS.map((g) => GROUP_LABELS[g]) },
    yAxis: { type: 'value', name: 'MAPE (%)' },
    series: models.map((model) => ({
      name: model.toUpperCase(),
      type: 'line',
      symbolSize: 8,
      data: GROUPS.map((g) => {
        const row = rows.find((r) => r.model === model && r.feature_group === g)
        return row ? Number(row.mape.toFixed(2)) : null
      }),
    })),
  }

  return (
    <div style={{ display: 'grid', gap: 16 }}>
      {error && <Alert type="error" title={error} showIcon />}

      <Card title="特征消融实验（每增加一组特征的边际效果）">
        <ReactECharts option={option} style={{ height: 420 }} notMerge />
      </Card>

      <Card title="消融结果明细">
        <Table
          rowKey={(r) => `${r.model}-${r.feature_group}`}
          columns={COLUMNS}
          dataSource={sortedRows}
          pagination={false}
        />
      </Card>

      <Card title="说明">
        横轴为累加式特征组：F0 时间特征 → F1 增加滞后特征 → F2 增加滚动统计 → F3 增加节假日特征。
        曲线下降表示加入该组特征后误差降低，说明该组特征有效；上升或持平说明该组特征未带来增益。
      </Card>
    </div>
  )
}
