import type { CpuStageTimingsMs, GpuPassTimingsMs } from './renderer';
import type { HierarchyStats } from './lod-cache';
import type { CameraStarfieldStats } from './subsystems/camera-starfield';

export interface LodLevelCounts {
  l0: number;
  l1: number;
  l2: number;
  l3Plus: number;
  baseStars: number;
  octreeDynamic: number;
  totalActive: number;
}

export interface PerfMonitorSnapshot {
  sampleCount: number;
  fpsMean: number;
  fpsP50: number;
  rafP50Ms: number;
  rafP95Ms: number;
  rafP99Ms: number;
  rafMeanMs: number;
  rafMaxMs: number;
  lastRafMs: number;
  cpuP50Ms: number;
  cpuP95Ms: number;
  lastCpuStages: CpuStageTimingsMs;
  hasGpuTimestamps: boolean;
  gpuTimestampStatus: 'hardware-timestamp-query' | 'unsupported-by-browser';
  gpuSpanP50Ms: number;
  gpuSpanP95Ms: number;
  lastGpuPasses: GpuPassTimingsMs | null;
  droppedOver16_7: number;
  droppedOver25_0: number;
  longFramesOver50_0: number;
  mainThreadLongTasksOver50_0: number;
  maxMainThreadLongTaskMs: number;
  lodCounts: LodLevelCounts;
}

function percentileSorted(sorted: Float64Array, count: number, q: number): number {
  if (count <= 0) return 0;
  if (count === 1) return sorted[0] ?? 0;
  const pos = Math.min(Math.max(q, 0), 1) * (count - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, count - 1);
  const frac = pos - lo;
  return (sorted[lo] ?? 0) * (1 - frac) + (sorted[hi] ?? 0) * frac;
}

/**
 * Zero-GC rolling performance monitor driven strictly by `requestAnimationFrame` timestamps
 * + WebGPU hardware `timestamp-query` pass durations + Chromium `PerformanceObserver('longtask')`.
 */
export class FramePerformanceMonitor {
  readonly capacity: number;
  private readonly rafRing: Float64Array;
  private readonly cpuRing: Float64Array;
  private readonly gpuSpanRing: Float64Array;
  private readonly sortScratch: Float64Array;

  private head = 0;
  private count = 0;
  private gpuSampleCount = 0;
  private gpuHead = 0;
  private prevRenderedRafMs = -1;
  private wasRenderingPrevTick = false;

  private dropped16_7 = 0;
  private dropped25_0 = 0;
  private longFrames50_0 = 0;
  private longTaskCount50_0 = 0;
  private maxLongTaskMs = 0;

  private hasGpuTs = false;
  private lastRafMs = 0;
  private lastCpu: CpuStageTimingsMs = {
    hierarchyMs: 0,
    starfieldMs: 0,
    uniformUploadMs: 0,
    lodSpawnCpuMs: 0,
    totalMs: 0,
  };
  private lastGpu: GpuPassTimingsMs | null = null;
  private lastLod: LodLevelCounts = {
    l0: 0,
    l1: 0,
    l2: 0,
    l3Plus: 0,
    baseStars: 0,
    octreeDynamic: 0,
    totalActive: 0,
  };

  private longTaskObserver: PerformanceObserver | null = null;

  constructor(capacity = 240) {
    this.capacity = Math.max(32, capacity);
    this.rafRing = new Float64Array(this.capacity);
    this.cpuRing = new Float64Array(this.capacity);
    this.gpuSpanRing = new Float64Array(this.capacity);
    this.sortScratch = new Float64Array(this.capacity);
    this.installLongTaskObserver();
  }

  private installLongTaskObserver(): void {
    if (typeof PerformanceObserver === 'undefined') return;
    try {
      const supported = PerformanceObserver.supportedEntryTypes ?? [];
      if (!supported.includes('longtask')) return;
      this.longTaskObserver = new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          if (entry.duration > 50.0) {
            this.longTaskCount50_0++;
            if (entry.duration > this.maxLongTaskMs) {
              this.maxLongTaskMs = entry.duration;
            }
          }
        }
      });
      this.longTaskObserver.observe({ type: 'longtask', buffered: false });
    } catch {
      // Ignore environments without Long Tasks API
    }
  }

  reset(): void {
    this.head = 0;
    this.count = 0;
    this.gpuHead = 0;
    this.gpuSampleCount = 0;
    this.prevRenderedRafMs = -1;
    this.wasRenderingPrevTick = false;
    this.dropped16_7 = 0;
    this.dropped25_0 = 0;
    this.longFrames50_0 = 0;
    this.longTaskCount50_0 = 0;
    this.maxLongTaskMs = 0;
    this.lastRafMs = 0;
  }

  notifyIdleTick(): void {
    this.wasRenderingPrevTick = false;
  }

  /**
   * Record one rendered `requestAnimationFrame` callback using the browser's monotonic `rafTimestampMs`.
   */
  recordRenderedRafFrame(
    rafTimestampMs: number,
    hasTimestampQuery: boolean,
    cpuStages: CpuStageTimingsMs | undefined,
    gpuPasses: GpuPassTimingsMs | null | undefined,
    hierarchy: HierarchyStats,
    starfield: CameraStarfieldStats,
    activeSplatCount: number,
  ): void {
    this.hasGpuTs = hasTimestampQuery;
    if (cpuStages) {
      this.lastCpu = cpuStages;
    }
    if (gpuPasses) {
      this.lastGpu = gpuPasses;
      this.gpuSpanRing[this.gpuHead] = gpuPasses.gpuSpanMs;
      this.gpuHead = (this.gpuHead + 1) % this.capacity;
      if (this.gpuSampleCount < this.capacity) this.gpuSampleCount++;
    }

    this.lastLod = {
      l0: hierarchy.activeL0,
      l1: hierarchy.activeL1,
      l2: hierarchy.activeL2,
      l3Plus: hierarchy.activeL3 ?? 0,
      baseStars: starfield.baseStarCount,
      octreeDynamic: starfield.dynamicPrimCount,
      totalActive: activeSplatCount,
    };

    if (this.wasRenderingPrevTick && this.prevRenderedRafMs >= 0) {
      const dt = rafTimestampMs - this.prevRenderedRafMs;
      // Guard only against negative clock steps or >10s OS sleep suspension
      if (dt > 0 && dt < 10000) {
        this.lastRafMs = dt;
        this.rafRing[this.head] = dt;
        this.cpuRing[this.head] = cpuStages ? cpuStages.totalMs : 0;
        this.head = (this.head + 1) % this.capacity;
        if (this.count < this.capacity) this.count++;

        if (dt > 16.7) this.dropped16_7++;
        if (dt > 25.0) this.dropped25_0++;
        if (dt > 50.0) this.longFrames50_0++;
      }
    }

    this.prevRenderedRafMs = rafTimestampMs;
    this.wasRenderingPrevTick = true;
  }

  private computeStats(ring: Float64Array, n: number): {
    p50: number;
    p95: number;
    p99: number;
    mean: number;
    max: number;
  } {
    if (n <= 0) return { p50: 0, p95: 0, p99: 0, mean: 0, max: 0 };
    let sum = 0;
    let maxVal = 0;
    for (let i = 0; i < n; i++) {
      const v = ring[i] ?? 0;
      this.sortScratch[i] = v;
      sum += v;
      if (v > maxVal) maxVal = v;
    }
    const sub = this.sortScratch.subarray(0, n);
    sub.sort();
    return {
      p50: percentileSorted(sub, n, 0.50),
      p95: percentileSorted(sub, n, 0.95),
      p99: percentileSorted(sub, n, 0.99),
      mean: sum / n,
      max: maxVal,
    };
  }

  getSnapshot(): PerfMonitorSnapshot {
    const raf = this.computeStats(this.rafRing, this.count);
    const cpu = this.computeStats(this.cpuRing, this.count);
    const gpu = this.computeStats(this.gpuSpanRing, this.gpuSampleCount);
    return {
      sampleCount: this.count,
      fpsMean: raf.mean > 0 ? 1000.0 / raf.mean : 0,
      fpsP50: raf.p50 > 0 ? 1000.0 / raf.p50 : 0,
      rafP50Ms: Number(raf.p50.toFixed(3)),
      rafP95Ms: Number(raf.p95.toFixed(3)),
      rafP99Ms: Number(raf.p99.toFixed(3)),
      rafMeanMs: Number(raf.mean.toFixed(3)),
      rafMaxMs: Number(raf.max.toFixed(3)),
      lastRafMs: Number(this.lastRafMs.toFixed(3)),
      cpuP50Ms: Number(cpu.p50.toFixed(3)),
      cpuP95Ms: Number(cpu.p95.toFixed(3)),
      lastCpuStages: this.lastCpu,
      hasGpuTimestamps: this.hasGpuTs,
      gpuTimestampStatus: this.hasGpuTs ? 'hardware-timestamp-query' : 'unsupported-by-browser',
      gpuSpanP50Ms: Number(gpu.p50.toFixed(3)),
      gpuSpanP95Ms: Number(gpu.p95.toFixed(3)),
      lastGpuPasses: this.lastGpu,
      droppedOver16_7: this.dropped16_7,
      droppedOver25_0: this.dropped25_0,
      longFramesOver50_0: this.longFrames50_0,
      mainThreadLongTasksOver50_0: this.longTaskCount50_0,
      maxMainThreadLongTaskMs: Number(this.maxLongTaskMs.toFixed(3)),
      lodCounts: this.lastLod,
    };
  }

  /**
   * Draw a crisp, low-overhead rolling frame-time bar sparkline with 16.7 ms & 33.3 ms budget lines.
   */
  renderGraphToCanvas(canvas: HTMLCanvasElement): void {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = 'rgba(10, 14, 23, 0.85)';
    ctx.fillRect(0, 0, w, h);

    const maxScaleMs = 50.0;
    const yForMs = (ms: number): number =>
      Math.max(1, h - 2 - Math.min(ms / maxScaleMs, 1.0) * (h - 4));

    // Reference lines: 16.67 ms (60 FPS) & 33.33 ms (30 FPS)
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = 'rgba(52, 211, 153, 0.45)';
    const y60 = yForMs(16.67);
    ctx.beginPath();
    ctx.moveTo(0, y60);
    ctx.lineTo(w, y60);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(251, 191, 36, 0.40)';
    const y30 = yForMs(33.33);
    ctx.beginPath();
    ctx.moveTo(0, y30);
    ctx.lineTo(w, y30);
    ctx.stroke();
    ctx.setLineDash([]);

    if (this.count <= 0) return;
    const nDraw = Math.min(this.count, w);
    const barW = Math.max(1, w / this.capacity);
    const oldest = this.count < this.capacity ? 0 : this.head;

    for (let i = Math.max(0, this.count - nDraw); i < this.count; i++) {
      const idx = (oldest + i) % this.capacity;
      const ms = this.rafRing[idx] ?? 0;
      if (ms <= 16.8) ctx.fillStyle = '#34d399';
      else if (ms <= 25.0) ctx.fillStyle = '#fbbf24';
      else if (ms <= 50.0) ctx.fillStyle = '#fb923c';
      else ctx.fillStyle = '#f87171';

      const x = Math.floor((i / this.capacity) * w);
      const y = yForMs(ms);
      ctx.fillRect(x, y, Math.max(1, Math.ceil(barW - 0.35)), Math.max(1, h - 1 - y));
    }
  }
}
