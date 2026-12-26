export type OrbState =
  | 'sleeping'
  | 'listening'
  | 'transcribing'
  | 'thinking'
  | 'tool_running'
  | 'approval_needed'
  | 'speaking'

export interface AudioSpectrum {
  /** Normalized 0..1 bass/fundamental voice energy */
  bass: number
  /** Normalized 0..1 mid vocal formants */
  mid: number
  /** Normalized 0..1 high sibilance/sparkle */
  treble: number
  /** Normalized 0..1 overall amplitude */
  level: number
}

/** Public contract for plug-and-play orb visualizer skins/shaders. */
export interface VisualizerProps {
  state: OrbState
  /** Live audio bands getter invoked at 60fps inside requestAnimationFrame (avoids React re-renders). */
  getSpectrum: () => AudioSpectrum
  size?: number
}
