export interface ApiResponse<T> {
  code: number
  message: string
  data: T
}

export interface SeriesPoint {
  timestamp: string
  load: number
  is_holiday: number
  is_anomaly: number
}

export interface OverviewStats {
  start: string
  end: string
  rows: number
  mean: number
  max: number
  min: number
  missing_ratio: number
  anomaly_ratio: number
}

export interface ForecastPoint {
  hour: number
  y_true: number
  y_pred: number
}

export interface Metrics {
  mae: number
  rmse: number
  mape: number
}

export interface MetricRow extends Metrics {
  model: string
}

export interface HourlyRow {
  model: string
  hourly_mape: number[]
}

export interface AblationRow {
  model: string
  feature_group: string
  mae: number
  rmse: number
  mape: number
}
