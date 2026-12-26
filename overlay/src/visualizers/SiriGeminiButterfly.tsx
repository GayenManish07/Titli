import { useEffect, useRef } from 'react'
import type { OrbState, VisualizerProps } from './types'

const VERT_SRC = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`

/**
 * Luminous holographic pink butterfly visualizer (WebGL2 GLSL ES 3.00).
 * Combines a symmetrical fluttering 3D butterfly silhouette (forewings, hindwings,
 * slender crystal body, curved antennae) with Siri/Gemini volumetric aurora plasma,
 * iridescent wing veins, internal wing glitter, and drifting 4-point stardust sparkles.
 */
const FRAG_SRC = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 fragColor;

uniform float u_time;
uniform float u_bass;
uniform float u_mid;
uniform float u_treble;
uniform float u_level;
uniform vec3 u_colA;
uniform vec3 u_colB;
uniform vec3 u_colC;
uniform float u_spinSpeed;
uniform float u_turbulence;
uniform float u_pulse;

// Fast 3D simplex noise (Ashima)
vec4 permute(vec4 x) { return mod(((x * 34.0) + 1.0) * x, 289.0); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

float snoise(vec3 v) {
  const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
  const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);
  vec3 i  = floor(v + dot(v, C.yyy));
  vec3 x0 = v - i + dot(i, C.xxx);
  vec3 g = step(x0.yzx, x0.xyz);
  vec3 l = 1.0 - g;
  vec3 i1 = min(g.xyz, l.zxy);
  vec3 i2 = max(g.xyz, l.zxy);
  vec3 x1 = x0 - i1 + C.xxx;
  vec3 x2 = x0 - i2 + C.yyy;
  vec3 x3 = x0 - D.yyy;
  i = mod(i, 289.0);
  vec4 p = permute(permute(permute(
             i.z + vec4(0.0, i1.z, i2.z, 1.0))
           + i.y + vec4(0.0, i1.y, i2.y, 1.0))
           + i.x + vec4(0.0, i1.x, i2.x, 1.0));
  float n_ = 1.0 / 7.0;
  vec3 ns = n_ * D.wyz - D.xzx;
  vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
  vec4 x_ = floor(j * ns.z);
  vec4 y_ = floor(j - 7.0 * x_);
  vec4 x = x_ * ns.x + ns.yyyy;
  vec4 y = y_ * ns.x + ns.yyyy;
  vec4 h = 1.0 - abs(x) - abs(y);
  vec4 b0 = vec4(x.xy, y.xy);
  vec4 b1 = vec4(x.zw, y.zw);
  vec4 s0 = floor(b0) * 2.0 + 1.0;
  vec4 s1 = floor(b1) * 2.0 + 1.0;
  vec4 sh = -step(h, vec4(0.0));
  vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
  vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;
  vec3 p0 = vec3(a0.xy, h.x);
  vec3 p1 = vec3(a0.zw, h.y);
  vec3 p2 = vec3(a1.xy, h.z);
  vec3 p3 = vec3(a1.zw, h.w);
  vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
  p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
  vec4 m = max(0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
  m = m * m;
  return 42.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

mat2 rot2(float a) {
  float s = sin(a), c = cos(a);
  return mat2(c, -s, s, c);
}

float smin(float a, float b, float k) {
  float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
  return mix(b, a, h) - k * h * (1.0 - h);
}

float sdSegment(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a, ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
  return length(pa - ba * h);
}

// Exact signed distance to a convex/simple 4-vertex polygon (CCW winding)
float sdQuad(vec2 p, vec2 v0, vec2 v1, vec2 v2, vec2 v3) {
  vec2 v[4];
  v[0] = v0; v[1] = v1; v[2] = v2; v[3] = v3;
  float d = dot(p - v[0], p - v[0]);
  float s = 1.0;
  for (int i = 0, j = 3; i < 4; j = i, i++) {
    vec2 e = v[j] - v[i];
    vec2 w = p - v[i];
    vec2 b = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-6), 0.0, 1.0);
    d = min(d, dot(b, b));
    bvec3 cond = bvec3(p.y >= v[i].y, p.y < v[j].y, e.x * w.y > e.y * w.x);
    if (all(cond) || all(not(cond))) s = -s;
  }
  return s * sqrt(d);
}

// Sharply sculpted swallowtail butterfly wing SDF in mirrored half-plane q = (|x|, y)
float butterflyWingsSdf(vec2 q, float wingScale) {
  vec2 s = q / max(wingScale, 0.001);

  // Subtle upward aerodynamic arch on the leading edge of the forewing
  vec2 sf = s;
  sf.y -= 0.055 * sin(clamp(s.x / 0.78, 0.0, 1.0) * 3.14159);
  // Crisp swept forewing with pointed upper-outer apex tip (0.78, 0.57)
  float dFore = sdQuad(
    sf,
    vec2(0.02, -0.03),   // lower thorax root
    vec2(0.56, 0.04),    // outer tornus corner
    vec2(0.78, 0.57),    // sharp swept upper apex tip
    vec2(0.02, 0.08)     // upper thorax root
  ) - 0.036;
  // Delicate scalloped contour along the outer forewing margin
  dFore -= 0.011 * sin(s.y * 19.0) * smoothstep(0.32, 0.65, s.x) * (1.0 - smoothstep(0.12, 0.54, s.y));

  // Sculpted lower hindwing with sleek pointed swallowtail tip (0.43, -0.57)
  vec2 sh = s;
  sh.x -= 0.035 * sin(clamp(-s.y / 0.58, 0.0, 1.0) * 3.14159);
  float dHind = sdQuad(
    sh,
    vec2(0.02, -0.04),   // thorax waist
    vec2(0.08, -0.34),   // inner trailing edge
    vec2(0.43, -0.57),   // sharp swallowtail lower tip
    vec2(0.50, -0.09)    // outer hindwing shoulder
  ) - 0.030;
  // Crisp delicate tail extension pointing down-outward from the hindwing tip
  float tailT = 1.0 - smoothstep(-0.66, -0.45, s.y);
  float dTail = sdSegment(s, vec2(0.36, -0.45), vec2(0.48, -0.66)) - mix(0.028, 0.009, tailT);
  dHind = smin(dHind, dTail, 0.025);

  // Tight crisp notch between forewing and hindwing
  return smin(dFore, dHind, 0.022) * wingScale;
}

// 4-point sparkle starlight helper
float sparkleStar(vec2 dp, float sharpness) {
  vec2 a = abs(dp) + vec2(1e-4);
  float lp = pow(pow(a.x, 0.52) + pow(a.y, 0.52), 1.923);
  return exp(-lp * sharpness);
}

void main() {
  vec2 p = v_uv;
  // Gentle hovering float
  float hoverY = 0.025 * sin(u_time * 2.1) + u_bass * 0.022;
  float hoverTilt = 0.045 * sin(u_time * 1.35);
  vec2 bp = rot2(hoverTilt) * (p - vec2(0.0, hoverY));
  float dist = length(bp);

  // 3D foreshortened wing flutter (calm breathing -> energetic audio-reactive wingbeats)
  float flapSpeed = 2.5 + u_spinSpeed * 1.45;
  float flapAmp = 0.26 + u_level * 0.34 + u_bass * 0.18 + u_pulse * 0.08;
  float flapWave = sin(u_time * flapSpeed);
  float flapAngle = flapWave * flapAmp;
  float wingForeshorten = mix(1.0, 0.64 + 0.36 * cos(flapAngle * 1.8), 1.0);

  vec2 q = vec2(abs(bp.x), bp.y);
  // Apply 3D wing perspective outside the slender center thorax
  float wingBlend = smoothstep(0.025, 0.12, q.x);
  vec2 wq = q;
  wq.x = mix(q.x, q.x / max(wingForeshorten, 0.45), wingBlend);
  wq.y -= flapAngle * 0.14 * q.x * wingBlend;

  float wingScale = 0.96 + u_level * 0.11 + u_bass * 0.06 + u_pulse * 0.022 * sin(u_time * 3.0);
  float dWings = butterflyWingsSdf(wq, wingScale);

  // Slender luminous crystal body + head + delicate curved antennae
  float bodySeg = sdSegment(q, vec2(0.0, -0.27), vec2(0.0, 0.17));
  float bodyRad = mix(0.024, 0.040, smoothstep(-0.27, 0.08, q.y)) * (1.0 - 0.18 * smoothstep(0.08, 0.18, q.y));
  float dBody = bodySeg - bodyRad;
  float dHead = length(q - vec2(0.0, 0.21)) - 0.044;
  float dTorso = smin(dBody, dHead, 0.025);

  // Graceful outward-sweeping antennae with tiny glowing tips
  float dAnt1 = sdSegment(q, vec2(0.014, 0.24), vec2(0.065, 0.36)) - 0.008;
  float dAnt2 = sdSegment(q, vec2(0.065, 0.36), vec2(0.145, 0.43 + 0.02 * sin(u_time * 3.0))) - 0.007;
  float dAntTip = length(q - vec2(0.145, 0.43 + 0.02 * sin(u_time * 3.0))) - 0.018;
  float dAntenna = min(min(dAnt1, dAnt2), dAntTip);

  float dFull = min(smin(dWings, dTorso, 0.018), dAntenna);
  float wingMask = 1.0 - smoothstep(-0.006, 0.007, dWings);
  float bodyMask = 1.0 - smoothstep(-0.006, 0.008, dTorso);
  float antMask = 1.0 - smoothstep(-0.005, 0.007, dAntenna);
  float shapeMask = max(max(wingMask, bodyMask), antMask);

  // Crisp luminous spun-glass border trace that highlights the sharp wingtips
  float crispRim = exp(-abs(dWings) * 56.0) * (0.72 + u_level * 0.55);

  // Beveled 3D crystal dome normal for orb-like volumetric glass shading
  float depth = clamp(-dWings / 0.20, 0.0, 1.0);
  float domeZ = sqrt(depth);
  vec2 eps = vec2(0.005, 0.0);
  vec2 wGrad = vec2(
    butterflyWingsSdf(wq + eps.xy, wingScale) - butterflyWingsSdf(wq - eps.xy, wingScale),
    butterflyWingsSdf(wq + eps.yx, wingScale) - butterflyWingsSdf(wq - eps.yx, wingScale)
  );
  vec3 normal = normalize(vec3(wGrad * 12.0, max(domeZ * 1.15, 0.22)));

  // Swirling 3D Siri/Gemini fluid aurora plasma inside the pink wings
  float t = u_time * u_spinSpeed;
  vec3 nCoord = vec3(wq * 1.75, domeZ * 0.95);
  nCoord.xz = rot2(t * 0.36) * nCoord.xz;
  nCoord.yz = rot2(t * 0.25) * nCoord.yz;

  float n1 = snoise(nCoord * (1.7 + u_turbulence * 0.55) + vec3(0.0, t * 0.65, -t * 0.45));
  float n2 = snoise(nCoord * 3.1 + vec3(n1 * 1.3, -t * 0.85, t * 0.55));
  float n3 = snoise(nCoord * 5.2 - vec3(t * 0.72, n2 * 1.0, n1 * 0.85));

  float ribbon1 = smoothstep(-0.22, 0.68, sin((nCoord.x * 2.4 + n1 * 2.2 + n2 * 0.85) * 2.0 + t * 1.2));
  float ribbon2 = smoothstep(-0.28, 0.72, cos((nCoord.y * 2.3 - n2 * 2.0 + n3 * 0.7) * 2.1 - t * 1.45));

  vec3 plasma = mix(u_colA, u_colB, ribbon1);
  plasma = mix(plasma, u_colC, ribbon2 * (0.62 + u_treble * 0.38));

  // Delicate luminous butterfly wing veins radiating from the thorax
  float wingAng = atan(wq.y - 0.02, max(wq.x, 0.001));
  float veinPattern = pow(0.5 + 0.5 * cos(wingAng * 9.0 + n1 * 1.25), 7.0);
  float veinMask = smoothstep(0.08, 0.52, length(wq)) * (1.0 - smoothstep(0.58, 0.75, length(wq)));
  float veins = veinPattern * veinMask * (0.36 + u_mid * 0.45);

  // Subtle wingtip jewel eyespot shimmer on forewings
  float eyeSpot = exp(-dot(wq - vec2(0.45, 0.28), wq - vec2(0.45, 0.28)) * 42.0);
  float lowerSpot = exp(-dot(wq - vec2(0.31, -0.26), wq - vec2(0.31, -0.26)) * 55.0);

  // Internal glittering fairy-dust sparkles across the translucent wings
  float glitterNoise = snoise(vec3(wq * 16.0, u_time * 1.9 + n1 * 2.0));
  float glitter = pow(max(0.0, glitterNoise), 5.5) * (0.75 + u_treble * 1.25 + u_level * 0.7);

  // Volumetric orb-like glass core + silk highlight + Fresnel rim
  float fresnel = pow(1.0 - clamp(normal.z, 0.0, 1.0), 2.1);
  float silk = pow(max(0.0, 0.5 + 0.5 * sin(n1 * 4.4 + n2 * 3.0 + t)), 3.6);
  vec3 wingColor = mix(u_colA * 0.32, plasma, 0.65 + depth * 0.35);
  wingColor += plasma * (0.35 + u_level * 0.62);
  wingColor += mix(u_colC, vec3(1.0, 0.94, 0.98), 0.65) * (veins + (eyeSpot + lowerSpot) * (0.45 + u_mid * 0.45));
  wingColor += vec3(1.0, 0.93, 0.99) * silk * (0.24 + u_treble * 0.48);
  wingColor += vec3(1.0, 0.96, 1.0) * glitter * 1.35;

  // Crystal Fresnel rim, crisp spun-glass wing edge & specular sheen
  vec3 rimCol = mix(u_colB, vec3(1.0, 0.94, 0.99), 0.6);
  wingColor += rimCol * fresnel * (0.95 + u_level * 0.45);
  wingColor += mix(u_colC, vec3(1.0, 0.96, 1.0), 0.72) * crispRim * 0.85;
  vec3 lightDir = normalize(vec3(-0.35, 0.55, 0.75));
  float spec = pow(max(dot(normal, lightDir), 0.0), 22.0);
  wingColor += vec3(1.0, 0.97, 1.0) * spec * 0.42;

  // Radiant pearl-pink butterfly body & glowing antennae
  vec3 bodyColor = mix(u_colA, vec3(1.0, 0.92, 0.98), 0.65) * (1.05 + u_level * 0.45);
  vec3 innerRgb = mix(wingColor, bodyColor, max(bodyMask, antMask * 0.9));

  // Soft pink aurora halo around the wings
  float wingHalo = exp(-max(dFull, 0.0) * 6.5) * (0.48 + u_level * 0.52);
  float outerBloom = exp(-dist * dist * 2.8) * (0.28 + u_bass * 0.34);

  // Seven twinkling 4-pointed stardust sparkles orbiting & trailing the butterfly wings
  float stardust = 0.0;
  for (int i = 0; i < 7; i++) {
    float fi = float(i);
    float orbA = u_time * (0.55 + fi * 0.16) * (0.65 + u_spinSpeed * 0.25) + fi * 1.37;
    float orbRx = 0.54 + 0.22 * sin(u_time * 1.1 + fi * 1.9) + u_level * 0.08;
    float orbRy = 0.46 + 0.20 * cos(u_time * 0.95 + fi * 2.3) + u_bass * 0.06;
    vec2 spPos = vec2(cos(orbA) * orbRx, sin(orbA) * orbRy);
    float tw = pow(0.5 + 0.5 * sin(u_time * (3.2 + fi * 0.9) + fi * 2.4), 2.0);
    float sz = mix(26.0, 42.0, fract(fi * 0.37));
    stardust += sparkleStar(bp - spPos, sz) * tw * (0.62 + u_treble * 0.75 + u_level * 0.45);
  }

  float angle = atan(bp.y, bp.x);
  vec3 haloColor = mix(u_colA, u_colB, 0.5 + 0.5 * sin(angle * 2.0 - u_time * 1.3));
  haloColor = mix(haloColor, u_colC, 0.35 + 0.35 * cos(angle * 3.0 + u_time * 1.1));

  vec3 glowLayer =
      haloColor * (wingHalo + outerBloom) +
      mix(u_colC, vec3(1.0, 0.95, 1.0), 0.72) * stardust;

  vec3 finalRgb = mix(glowLayer, innerRgb + glowLayer * 0.22, shapeMask);
  float alpha = clamp(
      shapeMask + wingHalo * 0.78 + outerBloom * 0.44 + stardust * 0.92,
      0.0,
      1.0
  );

  // Soft circular boundary feather so glow never clips into a square window edge
  float edgeFade = 1.0 - smoothstep(0.79, 0.98, dist);
  alpha *= edgeFade;

  // Premultiplied alpha for clean transparent Electron compositing
  fragColor = vec4(finalRgb * alpha, alpha);
}
`

interface Palette {
  a: [number, number, number]
  b: [number, number, number]
  c: [number, number, number]
  spin: number
  turb: number
  pulse: number
}

const STATE_PALETTES: Record<OrbState, Palette> = {
  sleeping: {
    a: [0.85, 0.28, 0.58],
    b: [0.96, 0.56, 0.78],
    c: [0.88, 0.72, 0.98],
    spin: 0.45,
    turb: 0.22,
    pulse: 0.3,
  },
  listening: {
    a: [0.98, 0.28, 0.62],
    b: [1.0, 0.62, 0.84],
    c: [0.92, 0.72, 1.0],
    spin: 0.9,
    turb: 0.55,
    pulse: 0.85,
  },
  transcribing: {
    a: [0.96, 0.26, 0.68],
    b: [0.9, 0.48, 1.0],
    c: [1.0, 0.76, 0.92],
    spin: 1.45,
    turb: 0.75,
    pulse: 1.05,
  },
  thinking: {
    a: [0.92, 0.22, 0.64],
    b: [0.78, 0.36, 0.98],
    c: [1.0, 0.74, 0.9],
    spin: 1.75,
    turb: 0.9,
    pulse: 1.15,
  },
  tool_running: {
    a: [0.98, 0.2, 0.58],
    b: [0.92, 0.42, 0.94],
    c: [1.0, 0.78, 0.42],
    spin: 2.25,
    turb: 1.15,
    pulse: 1.3,
  },
  approval_needed: {
    a: [1.0, 0.38, 0.52],
    b: [1.0, 0.74, 0.42],
    c: [1.0, 0.68, 0.82],
    spin: 1.1,
    turb: 0.48,
    pulse: 1.4,
  },
  speaking: {
    a: [1.0, 0.22, 0.64],
    b: [1.0, 0.58, 0.86],
    c: [0.86, 0.52, 1.0],
    spin: 1.4,
    turb: 1.25,
    pulse: 0.55,
  },
}

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const shader = gl.createShader(type)!
  gl.shaderSource(shader, src)
  gl.compileShader(shader)
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader)
    gl.deleteShader(shader)
    throw new Error(`Butterfly shader compile error: ${log}`)
  }
  return shader
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t
}

export function SiriGeminiButterfly({ state, getSpectrum, size = 232 }: VisualizerProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const stateRef = useRef<OrbState>(state)
  const spectrumRef = useRef(getSpectrum)

  stateRef.current = state
  spectrumRef.current = getSpectrum

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: true,
      premultipliedAlpha: true,
      powerPreference: 'high-performance',
    })
    if (!gl) return

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC)
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC)
    const prog = gl.createProgram()!
    gl.attachShader(prog, vs)
    gl.attachShader(prog, fs)
    gl.linkProgram(prog)
    gl.useProgram(prog)

    const quad = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, quad)
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW,
    )
    const posLoc = gl.getAttribLocation(prog, 'a_pos')
    gl.enableVertexAttribArray(posLoc)
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0)

    const uTime = gl.getUniformLocation(prog, 'u_time')
    const uBass = gl.getUniformLocation(prog, 'u_bass')
    const uMid = gl.getUniformLocation(prog, 'u_mid')
    const uTreble = gl.getUniformLocation(prog, 'u_treble')
    const uLevel = gl.getUniformLocation(prog, 'u_level')
    const uColA = gl.getUniformLocation(prog, 'u_colA')
    const uColB = gl.getUniformLocation(prog, 'u_colB')
    const uColC = gl.getUniformLocation(prog, 'u_colC')
    const uSpin = gl.getUniformLocation(prog, 'u_spinSpeed')
    const uTurb = gl.getUniformLocation(prog, 'u_turbulence')
    const uPulse = gl.getUniformLocation(prog, 'u_pulse')

    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    canvas.width = Math.round(size * dpr)
    canvas.height = Math.round(size * dpr)
    gl.viewport(0, 0, canvas.width, canvas.height)

    const cur = {
      a: [...STATE_PALETTES.listening.a] as [number, number, number],
      b: [...STATE_PALETTES.listening.b] as [number, number, number],
      c: [...STATE_PALETTES.listening.c] as [number, number, number],
      spin: 0.9,
      turb: 0.55,
      pulse: 0.85,
      bass: 0,
      mid: 0,
      treble: 0,
      level: 0,
    }

    let rafId = 0
    const t0 = performance.now()

    const render = (now: number) => {
      rafId = requestAnimationFrame(render)
      const st = stateRef.current
      if (st === 'sleeping') {
        gl.clearColor(0, 0, 0, 0)
        gl.clear(gl.COLOR_BUFFER_BIT)
        return
      }

      const pal = STATE_PALETTES[st] || STATE_PALETTES.listening
      const spec = spectrumRef.current()

      const colorSmooth = 0.06
      for (let i = 0; i < 3; i++) {
        cur.a[i] = lerp(cur.a[i], pal.a[i], colorSmooth)
        cur.b[i] = lerp(cur.b[i], pal.b[i], colorSmooth)
        cur.c[i] = lerp(cur.c[i], pal.c[i], colorSmooth)
      }
      cur.spin = lerp(cur.spin, pal.spin, 0.07)
      cur.turb = lerp(cur.turb, pal.turb, 0.07)
      cur.pulse = lerp(cur.pulse, pal.pulse, 0.07)

      const attack = 0.34
      const release = 0.14
      cur.bass = lerp(cur.bass, spec.bass, spec.bass > cur.bass ? attack : release)
      cur.mid = lerp(cur.mid, spec.mid, spec.mid > cur.mid ? attack : release)
      cur.treble = lerp(cur.treble, spec.treble, spec.treble > cur.treble ? attack : release)
      cur.level = lerp(cur.level, spec.level, spec.level > cur.level ? attack : release)

      gl.clearColor(0, 0, 0, 0)
      gl.clear(gl.COLOR_BUFFER_BIT)
      gl.uniform1f(uTime, (now - t0) / 1000.0)
      gl.uniform1f(uBass, cur.bass)
      gl.uniform1f(uMid, cur.mid)
      gl.uniform1f(uTreble, cur.treble)
      gl.uniform1f(uLevel, cur.level)
      gl.uniform3fv(uColA, cur.a)
      gl.uniform3fv(uColB, cur.b)
      gl.uniform3fv(uColC, cur.c)
      gl.uniform1f(uSpin, cur.spin)
      gl.uniform1f(uTurb, cur.turb)
      gl.uniform1f(uPulse, cur.pulse)

      gl.drawArrays(gl.TRIANGLES, 0, 6)
    }

    rafId = requestAnimationFrame(render)
    return () => {
      cancelAnimationFrame(rafId)
      gl.deleteBuffer(quad)
      gl.deleteProgram(prog)
      gl.deleteShader(vs)
      gl.deleteShader(fs)
    }
  }, [size])

  return (
    <canvas
      ref={canvasRef}
      style={{
        width: `${size}px`,
        height: `${size}px`,
        display: 'block',
        pointerEvents: 'none',
      }}
    />
  )
}
