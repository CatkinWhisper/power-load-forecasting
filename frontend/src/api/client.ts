import axios from 'axios'
import type {
  AblationRow,
  ApiResponse,
  ForecastPoint,
  HourlyRow,
  MetricRow,
  Metrics,
  OverviewStats,
  SeriesPoint,
} from '../types'

const http = axios.create({ baseURL: '/api', timeout: 15000 })

function unwrap<T>(payload: ApiResponse<T>): T {
  if (payload.code !== 0) throw new Error(payload.message)
  return payload.data
}

export async function fetchStatistics(): Promise<OverviewStats> {
  const { data } = await http.get<ApiResponse<OverviewStats>>('/overview/statistics')
  return unwrap(data)
}

export async function fetchSeries(start: string, end: string): Promise<SeriesPoint[]> {
  const { data } = await http.get<ApiResponse<SeriesPoint[]>>('/overview/series', {
    params: { start, end },
  })
  return unwrap(data)
}

export async function fetchForecast(
  date: string,
  model: string,
): Promise<{ points: ForecastPoint[]; metrics: Metrics }> {
  const { data } = await http.get('/forecast', { params: { date, model } })
  return unwrap(data)
}

export async function fetchMetrics(): Promise<MetricRow[]> {
  const { data } = await http.get('/comparison/metrics')
  return unwrap(data)
}

export async function fetchHourly(): Promise<HourlyRow[]> {
  const { data } = await http.get('/comparison/hourly')
  return unwrap(data)
}

export async function fetchAblation(): Promise<AblationRow[]> {
  const { data } = await http.get('/experiments/ablation')
  return unwrap(data)
}
