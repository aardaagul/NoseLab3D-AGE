export type Vec3 = [number, number, number];
export type ToolId = 'dorsal_hump' | 'tip_projection' | 'tip_rotation' | 'tip_width' | 'alar_base_width' | 'bridge_width' | 'radix_height' | 'nose_length' | 'columella' | 'alar_flare' | 'straightening' | 'supratip_break';
export type CameraId = 'front' | 'right45' | 'left45' | 'right90' | 'left90' | 'right135' | 'left135' | 'back' | 'bottom';
export type ToolValues = Record<ToolId, number>;
export interface Manifest {
  schema_version: '1.0'; job_id: string; backend_id: string; model_url: string;
  topology_id: string; coordinate_system: 'Y_UP_Z_FORWARD_METERS';
  scale: {meters_per_unit: 1; method: string; absolute_verified: boolean};
  regions_url: string; quality_warnings: string[]; timings_ms: Record<string, number>;
  synthetic: boolean; mesh_node: number; mesh_primitive: number;
  coverage?: Record<string, unknown>; landmarks?: Record<string, Vec3>; landmark_indices?: Record<string, number>;
  video_fusion?: {used: boolean; candidate_frames: number; frames_used: number; selected_yaws_deg: number[]; contribution: string[]};
  camera_poses?: Record<string, unknown>[]; framing?: {target: Vec3; distance_m: number};
}
export interface Region {indices: number[]; weights: number[]; pivot: Vec3}
export interface Regions {schema_version: '1.0'; topology_id: string; vertex_count: number; source_vertex_ids: number[]; regions: Partial<Record<ToolId, Region>>}
export interface Changes {schema_version: '1.0'; topology_id: string; applied: ToolValues}
export interface Job {job_id: string; status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'; stage: 'validate' | 'landmarks' | 'fit' | 'refine' | 'texture' | 'export' | 'browser_ready'; elapsed_ms: number; warnings: string[]; error: null | {code: string; message: string}; manifest_url?: string}
