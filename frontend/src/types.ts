export type Box = { x: number; y: number; width: number; height: number }
export type DetectedObject = { id: number; class_id: number; label: string; confidence: number; bbox: Box; mask: string }
export type Segmentation = { image: { width: number; height: number; preview: string }; inference_ms: number; model: string; objects: DetectedObject[] }
