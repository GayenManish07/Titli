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
 * Gemini-inspired glowing 4-pointed celestial star visualizer (WebGL2 GLSL ES 3.00).
 * Renders a smooth concave superellipse star with beveled 3D crystal-glass lighting,
 * swirling 3D simplex aurora plasma, audio-reactive ray extension & diffraction flares,
 * orbiting micro-sparkles, and smooth 7-state color palettes.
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

// Concave 4-pointed Gemini sparkle star signed distance approximation via Lp superellipse
float starField(vec2 q, float radius, float power) {
  vec2 a = abs(q) + vec2(1e-5);
  float lp = pow(pow(a.x, power) + pow(a.y, power), 1.0 / power);
  return lp - radius;
}

void main() {
  vec2 p = v_uv;
  float dist = length(p);

  // Gentle celestial drift + graceful spin when thinking / running tools
  float spinAngle =
      sin(u_time * 0.85) * 0.08 +
      u_time * max(0.0, u_spinSpeed - 0.85) * 0.36;
  vec2 sp = rot2(spinAngle) * p;
  float angle = atan(sp.y, sp.x);

  // Audio-reactive breathing: star expands and sharpens its 4 tips with speech energy
  float breathe = 0.028 * u_pulse * sin(u_time * 3.1);
  float radius = 0.62 + u_level * 0.12 + u_bass * 0.07 + breathe;
  float sharpness = clamp(0.56 - u_level * 0.065 - u_mid * 0.04, 0.44, 0.62);

  // Subtle organic ripple along the star arms
  float ripple =
      sin(angle * 4.0 + u_time * 2.4) * (0.006 + u_bass * 0.025) +
      cos(angle * 8.0 - u_time * 3.8) * (u_treble * 0.014);

  float sdf = starField(sp, radius + ripple, sharpness);
  // GLSL ES 3.00 compliant ascending smoothstep
  float starMask = 1.0 - smoothstep(-0.012, 0.016, sdf);

  // Secondary rotated ghost star (45 deg) creates luminous 8-ray crystalline depth on high energy
  vec2 spDiag = rot2(0.78539816) * sp;
  float diagRadius = radius * (0.44 + u_mid * 0.14 + u_treble * 0.08);
  float diagSdf = starField(spDiag, diagRadius, 0.50);
  float diagGlow = exp(-max(diagSdf, 0.0) * 11.0) * (0.34 + u_level * 0.55);

  // Beveled 3D jewel heightfield & surface normal inside the star
  float interiorDepth = clamp(-sdf / max(radius * 0.65, 0.001), 0.0, 1.0);
  float domeZ = sqrt(clamp(interiorDepth, 0.0, 1.0));
  vec2 gradApprox = vec2(
    starField(sp + vec2(0.004, 0.0), radius, sharpness) - starField(sp - vec2(0.004, 0.0), radius, sharpness),
    starField(sp + vec2(0.0, 0.004), radius, sharpness) - starField(sp - vec2(0.0, 0.004), radius, sharpness)
  );
  vec3 normal = normalize(vec3(gradApprox * 14.0, max(domeZ * 1.15, 0.18)));

  // Swirling 3D fluid plasma ribbons inside the star
  float t = u_time * u_spinSpeed;
  vec3 q = vec3(sp * 1.45, domeZ * 0.9);
  q.xz = rot2(t * 0.42) * q.xz;
  q.yz = rot2(t * 0.28) * q.yz;

  float n1 = snoise(q * (1.8 + u_turbulence * 0.55) + vec3(0.0, t * 0.72, -t * 0.48));
  float n2 = snoise(q * 3.2 + vec3(n1 * 1.35, -t * 0.85, t * 0.55));
  float n3 = snoise(q * 5.2 - vec3(t * 0.75, n2 * 1.0, n1 * 0.8));

  float ribbon1 = smoothstep(-0.22, 0.68, sin((q.x * 2.4 + n1 * 2.3 + n2 * 0.85) * 2.0 + t * 1.25));
  float ribbon2 = smoothstep(-0.28, 0.72, cos((q.y * 2.2 - n2 * 2.0 + n3 * 0.65) * 2.1 - t * 1.45));

  vec3 plasma = mix(u_colA, u_colB, ribbon1);
  plasma = mix(plasma, u_colC, ribbon2 * (0.65 + u_treble * 0.35));

  // Incandescent white-hot celestial core + faceted crystal rim sheen
  float coreHot = exp(-dist * dist * (5.2 - u_level * 1.8));
  float fresnel = pow(1.0 - clamp(normal.z, 0.0, 1.0), 2.1);
  vec3 starColor = mix(u_colA * 0.28, plasma, 0.68 + interiorDepth * 0.32);
  starColor += plasma * (0.38 + u_level * 0.65);
  starColor += vec3(0.95, 0.98, 1.0) * coreHot * (0.58 + u_level * 0.45);

  // Subtle crystalline specular + Fresnel rim
  vec3 rimCol = mix(u_colB, vec3(0.96, 0.98, 1.0), 0.52);
  starColor += rimCol * fresnel * (0.85 + u_level * 0.42);
  vec3 lightDir = normalize(vec3(-0.38, 0.55, 0.75));
  float spec = pow(max(dot(normal, lightDir), 0.0), 20.0);
  starColor += vec3(1.0) * spec * 0.42;

  // Anamorphic 4-axis starlight diffraction spikes extending softly beyond the tips
  float spikeH = exp(-abs(sp.y) * (19.0 - u_treble * 5.0)) * exp(-abs(sp.x) * 2.6);
  float spikeV = exp(-abs(sp.x) * (19.0 - u_treble * 5.0)) * exp(-abs(sp.y) * 2.6);
  float spikes = (spikeH + spikeV) * (0.36 + u_level * 0.55 + u_treble * 0.35);

  // Soft outer star-shaped aura + atmospheric bloom
  float starHalo = exp(-max(sdf, 0.0) * 6.8) * (0.52 + u_level * 0.52);
  float outerBloom = exp(-dist * dist * 3.1) * (0.26 + u_bass * 0.34);

  // Three tiny orbiting micro-sparkles around the star
  float sparkles = 0.0;
  for (int i = 0; i < 3; i++) {
    float fi = float(i);
    float orbA = u_time * (0.9 + fi * 0.35) * (0.6 + u_spinSpeed * 0.35) + fi * 2.094;
    float orbR = 0.58 + 0.14 * sin(u_time * 1.4 + fi * 1.7) + u_level * 0.08;
    vec2 spPos = vec2(cos(orbA), sin(orbA)) * orbR;
    vec2 dp = p - spPos;
    float tw = 0.45 + 0.55 * sin(u_time * (3.8 + fi * 1.3) + fi * 2.0);
    float micro = exp(-pow(pow(abs(dp.x) + 1e-4, 0.55) + pow(abs(dp.y) + 1e-4, 0.55), 1.818) * 32.0);
    sparkles += micro * tw * (0.55 + u_treble * 0.55);
  }

  vec3 auraColor = mix(u_colA, u_colB, 0.5 + 0.5 * sin(angle * 2.0 - u_time * 1.3));
  auraColor = mix(auraColor, u_colC, 0.35 + 0.35 * cos(angle * 2.0 + u_time * 1.1));

  vec3 glowLayer =
      auraColor * (starHalo + outerBloom + diagGlow * 0.85) +
      mix(auraColor, vec3(0.96, 0.98, 1.0), 0.58) * (spikes + sparkles);

  vec3 finalRgb = mix(glowLayer, starColor + glowLayer * 0.22, starMask);
  float alpha = clamp(
      starMask + starHalo * 0.78 + diagGlow * 0.55 + spikes * 0.65 + outerBloom * 0.42 + sparkles * 0.85,
      0.0,
      1.0
  );

  // Smooth circular feather at canvas boundary (GLSL ES 3.00 ascending smoothstep)
  float edgeFade = 1.0 - smoothstep(0.78, 0.98, dist);
  alpha *= edgeFade;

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
    a: [0.15, 0.45, 0.95],
    b: [0.35, 0.25, 0.85],
    c: [0.1, 0.8, 0.95],
    spin: 0.4,
    turb: 0.2,
    pulse: 0.3,
  },
  listening: {
    a: [0.14, 0.5, 1.0],
    b: [0.06, 0.88, 0.96],
    c: [0.58, 0.76, 1.0],
    spin: 0.9,
    turb: 0.52,
    pulse: 0.85,
  },
  transcribing: {
    a: [0.24, 0.58, 1.0],
    b: [0.6, 0.42, 1.0],
    c: [0.38, 0.95, 1.0],
    spin: 1.5,
    turb: 0.75,
    pulse: 1.05,
  },
  thinking: {
    a: [0.34, 0.22, 0.98],
    b: [0.7, 0.3, 1.0],
    c: [0.3, 0.82, 1.0],
    spin: 1.85,
    turb: 0.88,
    pulse: 1.15,
  },
  tool_running: {
    a: [0.48, 0.22, 0.96],
    b: [0.96, 0.42, 0.78],
    c: [1.0, 0.76, 0.3],
    spin: 2.4,
    turb: 1.15,
    pulse: 1.3,
  },
  approval_needed: {
    a: [0.98, 0.5, 0.14],
    b: [1.0, 0.8, 0.26],
    c: [1.0, 0.38, 0.5],
    spin: 1.1,
    turb: 0.45,
    pulse: 1.45,
  },
  speaking: {
    a: [0.2, 0.64, 1.0],
    b: [0.78, 0.3, 1.0],
    c: [1.0, 0.46, 0.72],
    spin: 1.35,
    turb: 1.25,
    pulse: 0.5,
  },
}

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const shader = gl.createShader(type)!
  gl.shaderSource(shader, src)
  gl.compileShader(shader)
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader)
    gl.deleteShader(shader)
    throw new Error(`Star shader compile error: ${log}`)
  }
  return shader
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t
}

export function SiriGeminiStar({ state, getSpectrum, size = 224 }: VisualizerProps) {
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
      turb: 0.5,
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
