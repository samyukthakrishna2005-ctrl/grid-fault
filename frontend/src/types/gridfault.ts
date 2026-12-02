export interface FeederTelemetry {
  feeder_id: string;
  timestamp: string;
  fault_flag?: boolean;
  fault_risk?: number;
  load_mw?: number;
  ambient_temp_c?: number;
}

export interface SimulationRequest {
  feeder_id: string;
  ambient_temp_delta_c: number;
  load_surge_pct: number;
  load_transfer_pct: number;
  timestamp?: string;
}
