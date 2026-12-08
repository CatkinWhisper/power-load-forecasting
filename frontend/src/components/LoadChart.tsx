import ReactECharts from 'echarts-for-react'

interface Series {
  name: string
  data: number[]
  color?: string
}

interface Props {
  xData: (string | number)[]
  series: Series[]
  title?: string
  yName?: string
  anomalies?: (number | null)[]
  anomalyLabel?: string
}

export default function LoadChart({
  xData,
  series,
  title,
  yName,
  anomalies,
  anomalyLabel = '异常点',
}: Props) {
  const anomalySeries =
    anomalies?.some((v) => v != null) === true
      ? [
          {
            name: anomalyLabel,
            type: 'scatter' as const,
            data: anomalies,
            symbolSize: 9,
            itemStyle: { color: '#ff4d4f' },
            z: 10,
          },
        ]
      : []

  const option = {
    title: title ? { text: title, left: 'center' } : undefined,
    tooltip: { trigger: 'axis' },
    legend: { top: title ? 32 : 0 },
    grid: { left: 60, right: 24, top: title ? 72 : 40, bottom: 48 },
    xAxis: { type: 'category', data: xData },
    yAxis: { type: 'value', name: yName },
    series: [
      ...series.map((s) => ({
        name: s.name,
        type: 'line',
        showSymbol: false,
        smooth: true,
        data: s.data,
        lineStyle: s.color ? { color: s.color } : undefined,
      })),
      ...anomalySeries,
    ],
  }
  return <ReactECharts option={option} style={{ height: 380 }} notMerge />
}
