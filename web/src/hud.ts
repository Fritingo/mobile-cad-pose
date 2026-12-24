import { DEMO_YOUTUBE_URL, TARGET_MODEL_PRESETS } from './presets';
import type { AutotestResult, CameraIntrinsics, TrackingState, UnitScale } from './types';

export type InputSource = 'demo' | 'camera' | 'upload_video';

export type UnitScaleChoice = 'auto' | UnitScale;

export interface HudCallbacks {
  onInputSourceChange: (source: InputSource) => void;
  onVideoUpload: (file: File) => void;
  onPresetSelect: (presetId: string) => void;
  onGlbUpload: (file: File) => void;
  onUnitScaleChange: (scale: UnitScaleChoice) => void;
  onIntrinsicsOverride: (override: Partial<CameraIntrinsics> | null) => void;
  onZeroPose: () => void;
  onResetZeroPose: () => void;
  onTogglePlay: () => void;
  onSeek: (timeSec: number) => void;
  onPlaybackRateChange: (rate: number) => void;
  onForceRelocalize: () => void;
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

export class PoseHud {
  private root: HTMLElement;
  private stateBadge: HTMLElement;
  private metricsEl: HTMLElement;
  private bboxEl: HTMLElement;
  private statusEl: HTMLElement;
  private autotestEl: HTMLElement;
  private mockBannerEl: HTMLElement;
  private roiBox: HTMLElement;
  private fxInput: HTMLInputElement;
  private fyInput: HTMLInputElement;
  private cxInput: HTMLInputElement;
  private cyInput: HTMLInputElement;
  private presetSelect: HTMLSelectElement;
  private unitSelect: HTMLSelectElement;
  private videoBar: HTMLElement;
  private playBtn: HTMLButtonElement;
  private seekInput: HTMLInputElement;
  private timeEl: HTMLElement;
  private pitchValEl: HTMLElement;
  private yawValEl: HTMLElement;
  private rollValEl: HTMLElement;
  private pitchBarEl: HTMLElement;
  private yawBarEl: HTMLElement;
  private rollBarEl: HTMLElement;
  private transEl: HTMLElement;
  private tabButtons: NodeListOf<HTMLButtonElement>;
  private speedButtons: NodeListOf<HTMLButtonElement>;
  private isSeeking = false;

  constructor(root: HTMLElement, callbacks: HudCallbacks) {
    this.root = root;
    const presetOptions = TARGET_MODEL_PRESETS.map(
      (p) => `<option value="${p.id}">${p.label}</option>`,
    ).join('');

    this.root.innerHTML = /* html */ `
      <div id="roi-guide" style="
        position: absolute;
        left: 50%;
        top: 50%;
        transform: translate(-50%, -50%);
        width: 88vmin;
        height: 88vmin;
        border: 2px dashed rgba(0, 216, 255, 0.72);
        border-radius: 14px;
        box-shadow: 0 0 0 9999px rgba(0, 0, 0, 0.12);
        pointer-events: none;
      "></div>

      <div id="hud-mock-banner" style="
        display: none;
        position: absolute;
        top: 10px;
        left: 50%;
        transform: translateX(-50%);
        z-index: 20;
        max-width: min(92vw, 680px);
        background: rgba(185, 28, 28, 0.94);
        border: 1px solid #fca5a5;
        color: #fff;
        padding: 8px 14px;
        border-radius: 10px;
        font-size: 12px;
        font-weight: 600;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.45);
      "></div>

      <!-- Top Bar -->
      <div style="
        position: absolute;
        top: 10px;
        left: 10px;
        right: 10px;
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 8px;
        flex-wrap: wrap;
      ">
        <!-- Left: Source Tabs + Status & Metrics -->
        <div style="display:flex; flex-direction:column; gap:6px; max-width:300px;">
          <div class="hud-interactive" style="
            display: flex;
            gap: 4px;
            background: rgba(10, 14, 22, 0.82);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 10px;
            padding: 4px;
          ">
            <button data-source="demo" class="hud-tab-btn" type="button" style="flex:1; border:none; border-radius:7px; padding:5px 8px; font-size:11px; font-weight:600; cursor:pointer; background:#0284c7; color:#fff; white-space:nowrap;">PS5 示範影片</button>
            <button data-source="camera" class="hud-tab-btn" type="button" style="flex:1; border:none; border-radius:7px; padding:5px 8px; font-size:11px; font-weight:600; cursor:pointer; background:transparent; color:#cbd5e1; white-space:nowrap;">即時相機</button>
            <button data-source="upload_video" class="hud-tab-btn" type="button" style="flex:1; border:none; border-radius:7px; padding:5px 8px; font-size:11px; font-weight:600; cursor:pointer; background:transparent; color:#cbd5e1; white-space:nowrap;">上傳影片</button>
          </div>
          <input id="hud-video-input" type="file" accept="video/*" style="display:none;" />

          <div style="
            background: rgba(10, 14, 22, 0.78);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 10px;
            padding: 8px 10px;
            font-size: 12px;
            line-height: 1.45;
          ">
            <div style="display:flex; align-items:center; gap:8px; margin-bottom:4px;">
              <span id="hud-state-badge" style="
                display: inline-block;
                padding: 2px 8px;
                border-radius: 999px;
                font-weight: 700;
                font-size: 11px;
                background: #334155;
                color: #e2e8f0;
              ">INIT</span>
              <span id="hud-status" style="color:#94a3b8; font-size:11px;">Loading...</span>
            </div>
            <div id="hud-metrics" style="font-family: ui-monospace, SFMono-Regular, monospace; font-size: 11px; color: #e2e8f0;">
              ViT: -- ms | Trk: -- ms<br/>
              Inliers: -- (--%)<br/>
              Precision: -- | Templates: 0
            </div>
            <div id="hud-bbox" style="margin-top:4px; font-size:11px; color:#94a3b8;">
              BBox: --
            </div>
            <a href="${DEMO_YOUTUBE_URL}" target="_blank" rel="noopener noreferrer" class="hud-interactive" style="display:inline-block; margin-top:4px; font-size:10px; color:#38bdf8; text-decoration:none; pointer-events:auto;">
              YouTube 原始示範影片 ↗
            </a>
          </div>
        </div>

        <!-- Right: Model Presets + Upload + Pose Angle Panel -->
        <div style="display:flex; flex-direction:column; gap:6px; align-items:flex-end;">
          <div class="hud-interactive" style="
            background: rgba(10, 14, 22, 0.78);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 10px;
            padding: 8px 10px;
            font-size: 12px;
            display: flex;
            flex-direction: column;
            gap: 6px;
            width: 235px;
          ">
            <label style="display:flex; flex-direction:column; gap:2px;">
              <span style="color:#cbd5e1; font-size:11px;">3D 目標模型 (Preset)</span>
              <select id="hud-preset-select" style="background:#1e293b; color:#f8fafc; border:1px solid #334155; border-radius:6px; padding:4px 6px; font-size:11px;">
                ${presetOptions}
              </select>
            </label>
            <label style="display:flex; flex-direction:column; gap:2px;">
              <span style="color:#cbd5e1; font-size:11px;">自訂模型 (.glb)</span>
              <input id="hud-glb-input" type="file" accept=".glb,.gltf" style="font-size:10px; max-width:215px;" />
            </label>
            <label style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
              <span style="color:#cbd5e1; font-size:11px;">單位比例 (Unit)</span>
              <select id="hud-unit-select" style="background:#1e293b; color:#f8fafc; border:1px solid #334155; border-radius:6px; padding:2px 6px; font-size:11px;">
                <option value="auto" selected>Auto</option>
                <option value="m">m</option>
                <option value="cm">cm</option>
                <option value="mm">mm</option>
              </select>
            </label>
            <details>
              <summary style="cursor:pointer; color:#38bdf8; font-size:11px;">Camera Calibration</summary>
              <div style="display:grid; grid-template-columns: 1fr 1fr; gap:4px; margin-top:6px;">
                <label style="font-size:10px; color:#cbd5e1;">fx <input id="cal-fx" type="number" step="1" style="width:72px; background:#1e293b; color:#fff; border:1px solid #334155; border-radius:4px; padding:2px 4px;" /></label>
                <label style="font-size:10px; color:#cbd5e1;">fy <input id="cal-fy" type="number" step="1" style="width:72px; background:#1e293b; color:#fff; border:1px solid #334155; border-radius:4px; padding:2px 4px;" /></label>
                <label style="font-size:10px; color:#cbd5e1;">cx <input id="cal-cx" type="number" step="1" style="width:72px; background:#1e293b; color:#fff; border:1px solid #334155; border-radius:4px; padding:2px 4px;" /></label>
                <label style="font-size:10px; color:#cbd5e1;">cy <input id="cal-cy" type="number" step="1" style="width:72px; background:#1e293b; color:#fff; border:1px solid #334155; border-radius:4px; padding:2px 4px;" /></label>
              </div>
              <div style="display:flex; gap:6px; margin-top:6px;">
                <button id="cal-apply" type="button" style="flex:1; background:#0284c7; color:#fff; border:none; border-radius:5px; padding:3px 6px; font-size:11px; cursor:pointer;">Apply</button>
                <button id="cal-reset" type="button" style="flex:1; background:#334155; color:#fff; border:none; border-radius:5px; padding:3px 6px; font-size:11px; cursor:pointer;">Auto</button>
              </div>
            </details>
          </div>

          <!-- Controller Pose Angle Panel -->
          <div class="hud-interactive" style="
            background: rgba(10, 14, 22, 0.82);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(0, 216, 255, 0.25);
            border-radius: 10px;
            padding: 8px 10px;
            font-size: 11px;
            width: 235px;
          ">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
              <span style="font-weight:700; color:#38bdf8;">搖桿角度 (Pose Angles)</span>
              <span style="font-size:10px; color:#94a3b8;">YXZ</span>
            </div>

            <div style="display:flex; flex-direction:column; gap:5px; font-family: ui-monospace, SFMono-Regular, monospace;">
              <div>
                <div style="display:flex; justify-content:space-between;"><span>Pitch (俯仰)</span><span id="ang-pitch">0.0°</span></div>
                <div style="height:5px; background:#1e293b; border-radius:3px; overflow:hidden; position:relative;">
                  <div id="bar-pitch" style="position:absolute; top:0; bottom:0; left:50%; width:2px; background:#f97316; transform:translateX(-50%);"></div>
                </div>
              </div>
              <div>
                <div style="display:flex; justify-content:space-between;"><span>Yaw (偏航)</span><span id="ang-yaw">0.0°</span></div>
                <div style="height:5px; background:#1e293b; border-radius:3px; overflow:hidden; position:relative;">
                  <div id="bar-yaw" style="position:absolute; top:0; bottom:0; left:50%; width:2px; background:#22c55e; transform:translateX(-50%);"></div>
                </div>
              </div>
              <div>
                <div style="display:flex; justify-content:space-between;"><span>Roll (翻滾)</span><span id="ang-roll">0.0°</span></div>
                <div style="height:5px; background:#1e293b; border-radius:3px; overflow:hidden; position:relative;">
                  <div id="bar-roll" style="position:absolute; top:0; bottom:0; left:50%; width:2px; background:#38bdf8; transform:translateX(-50%);"></div>
                </div>
              </div>
            </div>

            <div id="pose-trans" style="margin-top:6px; font-family: ui-monospace, SFMono-Regular, monospace; font-size:10px; color:#cbd5e1;">
              X: 0.0 cm | Y: 0.0 cm | Z: 0.0 cm
            </div>

            <div style="display:flex; gap:6px; margin-top:6px;">
              <button id="btn-zero-pose" type="button" style="flex:1; background:#0284c7; color:#fff; border:none; border-radius:6px; padding:4px 6px; font-size:10px; font-weight:600; cursor:pointer;">歸零角度 (Zero)</button>
              <button id="btn-reset-zero" type="button" style="flex:1; background:#334155; color:#fff; border:none; border-radius:6px; padding:4px 6px; font-size:10px; font-weight:600; cursor:pointer;">重置 (Reset)</button>
            </div>
          </div>
        </div>
      </div>

      <!-- Bottom Video Playback Bar -->
      <div id="hud-video-bar" class="hud-interactive" style="
        position: absolute;
        bottom: 12px;
        left: 50%;
        transform: translateX(-50%);
        width: min(94vw, 680px);
        background: rgba(10, 14, 22, 0.84);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 12px;
        padding: 8px 12px;
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 11px;
      ">
        <button id="vid-play-btn" type="button" style="background:#0284c7; color:#fff; border:none; border-radius:6px; padding:4px 10px; font-size:11px; font-weight:600; cursor:pointer; min-width:52px;">暫停</button>
        <input id="vid-seek" type="range" min="0" max="100" step="0.05" value="0" style="flex:1; accent-color:#38bdf8; cursor:pointer;" />
        <span id="vid-time" style="font-family: ui-monospace, SFMono-Regular, monospace; font-size:10px; color:#cbd5e1; min-width:72px; text-align:center;">0:00 / 0:00</span>
        <div style="display:flex; gap:2px;">
          <button data-rate="0.25" class="vid-speed-btn" type="button" style="background:#1e293b; color:#cbd5e1; border:1px solid #334155; border-radius:4px; padding:2px 5px; font-size:10px; cursor:pointer;">0.25x</button>
          <button data-rate="0.5" class="vid-speed-btn" type="button" style="background:#1e293b; color:#cbd5e1; border:1px solid #334155; border-radius:4px; padding:2px 5px; font-size:10px; cursor:pointer;">0.5x</button>
          <button data-rate="1" class="vid-speed-btn" type="button" style="background:#0284c7; color:#fff; border:1px solid #38bdf8; border-radius:4px; padding:2px 5px; font-size:10px; cursor:pointer;">1x</button>
        </div>
        <button id="btn-reloc-now" type="button" style="background:#0f766e; color:#fff; border:none; border-radius:6px; padding:4px 8px; font-size:10px; font-weight:600; cursor:pointer; white-space:nowrap;">立即重定位</button>
      </div>

      <div id="hud-autotest" style="
        display: none;
        position: absolute;
        bottom: 64px;
        left: 12px;
        right: 12px;
        background: rgba(10, 14, 22, 0.88);
        border: 1px solid rgba(56, 189, 248, 0.4);
        border-radius: 10px;
        padding: 10px 12px;
        font-family: ui-monospace, SFMono-Regular, monospace;
        font-size: 11px;
        color: #e2e8f0;
      "></div>
    `;

    this.stateBadge = this.root.querySelector('#hud-state-badge')!;
    this.metricsEl = this.root.querySelector('#hud-metrics')!;
    this.bboxEl = this.root.querySelector('#hud-bbox')!;
    this.statusEl = this.root.querySelector('#hud-status')!;
    this.autotestEl = this.root.querySelector('#hud-autotest')!;
    this.mockBannerEl = this.root.querySelector('#hud-mock-banner')!;
    this.roiBox = this.root.querySelector('#roi-guide')!;

    this.fxInput = this.root.querySelector('#cal-fx')!;
    this.fyInput = this.root.querySelector('#cal-fy')!;
    this.cxInput = this.root.querySelector('#cal-cx')!;
    this.cyInput = this.root.querySelector('#cal-cy')!;
    this.presetSelect = this.root.querySelector('#hud-preset-select')!;
    this.unitSelect = this.root.querySelector('#hud-unit-select')!;
    this.videoBar = this.root.querySelector('#hud-video-bar')!;
    this.playBtn = this.root.querySelector('#vid-play-btn')!;
    this.seekInput = this.root.querySelector('#vid-seek')!;
    this.timeEl = this.root.querySelector('#vid-time')!;
    this.pitchValEl = this.root.querySelector('#ang-pitch')!;
    this.yawValEl = this.root.querySelector('#ang-yaw')!;
    this.rollValEl = this.root.querySelector('#ang-roll')!;
    this.pitchBarEl = this.root.querySelector('#bar-pitch')!;
    this.yawBarEl = this.root.querySelector('#bar-yaw')!;
    this.rollBarEl = this.root.querySelector('#bar-roll')!;
    this.transEl = this.root.querySelector('#pose-trans')!;
    this.tabButtons = this.root.querySelectorAll('.hud-tab-btn');
    this.speedButtons = this.root.querySelectorAll('.vid-speed-btn');

    const videoInput = this.root.querySelector('#hud-video-input') as HTMLInputElement;
    videoInput.addEventListener('change', () => {
      const file = videoInput.files?.[0];
      if (file) callbacks.onVideoUpload(file);
    });

    this.tabButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const src = btn.dataset.source as InputSource;
        this.setActiveSource(src);
        if (src === 'upload_video') {
          videoInput.click();
        }
        callbacks.onInputSourceChange(src);
      });
    });

    this.presetSelect.addEventListener('change', () => {
      callbacks.onPresetSelect(this.presetSelect.value);
    });

    const glbInput = this.root.querySelector('#hud-glb-input') as HTMLInputElement;
    glbInput.addEventListener('change', () => {
      const file = glbInput.files?.[0];
      if (file) callbacks.onGlbUpload(file);
    });

    this.unitSelect.addEventListener('change', () => {
      callbacks.onUnitScaleChange(this.unitSelect.value as UnitScaleChoice);
    });

    this.root.querySelector('#cal-apply')?.addEventListener('click', () => {
      const fx = Number(this.fxInput.value);
      const fy = Number(this.fyInput.value);
      const cx = Number(this.cxInput.value);
      const cy = Number(this.cyInput.value);
      if (Number.isFinite(fx) && Number.isFinite(fy) && Number.isFinite(cx) && Number.isFinite(cy) && fx > 0 && fy > 0) {
        callbacks.onIntrinsicsOverride({ fx, fy, cx, cy });
      }
    });

    this.root.querySelector('#cal-reset')?.addEventListener('click', () => {
      callbacks.onIntrinsicsOverride(null);
    });

    this.root.querySelector('#btn-zero-pose')?.addEventListener('click', () => {
      callbacks.onZeroPose();
    });

    this.root.querySelector('#btn-reset-zero')?.addEventListener('click', () => {
      callbacks.onResetZeroPose();
    });

    this.playBtn.addEventListener('click', () => {
      callbacks.onTogglePlay();
    });

    this.seekInput.addEventListener('pointerdown', () => {
      this.isSeeking = true;
    });
    this.seekInput.addEventListener('pointerup', () => {
      this.isSeeking = false;
      callbacks.onSeek(Number(this.seekInput.value));
    });
    this.seekInput.addEventListener('change', () => {
      this.isSeeking = false;
      callbacks.onSeek(Number(this.seekInput.value));
    });

    this.speedButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const rate = Number(btn.dataset.rate);
        this.speedButtons.forEach((b) => {
          const active = b === btn;
          b.style.background = active ? '#0284c7' : '#1e293b';
          b.style.color = active ? '#fff' : '#cbd5e1';
          b.style.borderColor = active ? '#38bdf8' : '#334155';
        });
        callbacks.onPlaybackRateChange(rate);
      });
    });

    this.root.querySelector('#btn-reloc-now')?.addEventListener('click', () => {
      callbacks.onForceRelocalize();
    });
  }

  setActiveSource(src: InputSource): void {
    this.tabButtons.forEach((btn) => {
      const active = btn.dataset.source === src;
      btn.style.background = active ? '#0284c7' : 'transparent';
      btn.style.color = active ? '#fff' : '#cbd5e1';
    });
    this.videoBar.style.display = src === 'camera' ? 'none' : 'flex';
  }

  setSelectedPreset(presetId: string): void {
    this.presetSelect.value = presetId;
  }

  getRoiRect(): DOMRect {
    return this.roiBox.getBoundingClientRect();
  }

  setRoiSize(px: number): void {
    const size = `${Math.max(40, Math.round(px))}px`;
    this.roiBox.style.width = size;
    this.roiBox.style.height = size;
  }

  showMockWarning(initError?: string): void {
    this.mockBannerEl.style.display = 'block';
    this.mockBannerEl.style.background = 'rgba(185, 28, 28, 0.94)';
    this.mockBannerEl.style.borderColor = '#fca5a5';
    this.mockBannerEl.textContent = initError
      ? `⚠️ WASM Engine Mock Fallback: ${initError}`
      : '⚠️ WASM Engine Mock Fallback: Running in mock mode (pose estimates are synthetic).';
  }

  showCpuBackendNotice(backendInfo?: string): void {
    this.mockBannerEl.style.display = 'block';
    this.mockBannerEl.style.background = 'rgba(180, 83, 9, 0.92)';
    this.mockBannerEl.style.borderColor = '#fcd34d';
    this.mockBannerEl.textContent = backendInfo
      ? `WASM SIMD CPU — WebGPU 不可用，已自動切換真實 CPU 推論 (${backendInfo})`
      : 'WASM SIMD CPU — WebGPU 不可用，已自動切換真實 CPU 推論';
  }

  setTrackingVisualState(state: TrackingState): void {
    if (state === 'TRACKING') {
      this.roiBox.style.borderColor = 'rgba(16, 255, 152, 0.25)';
      this.roiBox.style.boxShadow = '0 0 0 9999px rgba(0, 0, 0, 0.04)';
    } else {
      this.roiBox.style.borderColor = 'rgba(34, 243, 255, 0.85)';
      this.roiBox.style.boxShadow = '0 0 0 9999px rgba(0, 0, 0, 0.14)';
    }
  }

  setStatus(text: string): void {
    this.statusEl.textContent = text;
  }

  setBbox(dx: number, dy: number, dz: number): void {
    this.bboxEl.textContent = `BBox: ${dx.toFixed(3)} x ${dy.toFixed(3)} x ${dz.toFixed(3)} m`;
  }

  setDefaultIntrinsics(intrinsics: CameraIntrinsics): void {
    if (!this.fxInput.value) this.fxInput.value = intrinsics.fx.toFixed(1);
    if (!this.fyInput.value) this.fyInput.value = intrinsics.fy.toFixed(1);
    if (!this.cxInput.value) this.cxInput.value = intrinsics.cx.toFixed(1);
    if (!this.cyInput.value) this.cyInput.value = intrinsics.cy.toFixed(1);
  }

  updateVideoState(currentTime: number, duration: number, paused: boolean): void {
    this.playBtn.textContent = paused ? '播放' : '暫停';
    if (Number.isFinite(duration) && duration > 0) {
      this.seekInput.max = String(duration);
      if (!this.isSeeking) {
        this.seekInput.value = String(currentTime);
      }
      this.timeEl.textContent = `${formatTime(currentTime)} / ${formatTime(duration)}`;
    } else {
      this.timeEl.textContent = `${formatTime(currentTime)} / 0:00`;
    }
  }

  updatePoseAngles(pitchDeg: number, yawDeg: number, rollDeg: number, tGl: readonly number[]): void {
    this.pitchValEl.textContent = `${pitchDeg >= 0 ? '+' : ''}${pitchDeg.toFixed(1)}°`;
    this.yawValEl.textContent = `${yawDeg >= 0 ? '+' : ''}${yawDeg.toFixed(1)}°`;
    this.rollValEl.textContent = `${rollDeg >= 0 ? '+' : ''}${rollDeg.toFixed(1)}°`;

    const setBar = (el: HTMLElement, deg: number) => {
      const clamped = Math.max(-180, Math.min(180, deg));
      const pct = (Math.abs(clamped) / 180) * 50;
      el.style.width = `${Math.max(1.5, pct)}%`;
      el.style.left = clamped >= 0 ? '50%' : `${50 - pct}%`;
      el.style.transform = 'none';
    };
    setBar(this.pitchBarEl, pitchDeg);
    setBar(this.yawBarEl, yawDeg);
    setBar(this.rollBarEl, rollDeg);

    const tx = (tGl[0] ?? 0) * 100;
    const ty = (tGl[1] ?? 0) * 100;
    const tz = (tGl[2] ?? 0) * 100;
    this.transEl.textContent = `X: ${tx.toFixed(1)} cm | Y: ${ty.toFixed(1)} cm | Z: ${tz.toFixed(1)} cm`;
  }

  updateMetrics(opts: {
    state: TrackingState;
    vitMs: number;
    trackMs: number;
    inliers: number;
    inlierRatio: number;
    precision: string;
    templateCount: number;
  }): void {
    this.stateBadge.textContent = opts.state;
    const bg =
      opts.state === 'TRACKING'
        ? '#059669'
        : opts.state === 'LOST'
          ? '#dc2626'
          : '#334155';
    this.stateBadge.style.background = bg;

    const pct = Math.round(opts.inlierRatio * 100);
    this.metricsEl.innerHTML =
      `ViT: ${opts.vitMs.toFixed(1)} ms | Trk: ${opts.trackMs.toFixed(1)} ms<br/>` +
      `Inliers: ${opts.inliers} (${pct}%)<br/>` +
      `Precision: ${opts.precision} | Templates: ${opts.templateCount}`;
  }

  showAutotestResult(res: AutotestResult): void {
    this.autotestEl.style.display = 'block';
    const memStr =
      res.memoryDeltaBytes !== null
        ? `${(res.memoryDeltaBytes / (1024 * 1024)).toFixed(2)} MB`
        : 'n/a';
    this.autotestEl.innerHTML =
      `<strong>AUTOTEST ${res.passed ? 'PASS' : 'FAIL'}</strong> ` +
      `(precision=${res.precision}, mock=${res.usingMock})<br/>` +
      `Templates: ${res.templateCount} (${res.templateBuildMs.toFixed(1)} ms) | ` +
      `Console errors: ${res.consoleErrors}<br/>` +
      `Reloc x${res.relocCycles}: avg=${res.avgRelocMs.toFixed(2)} ms, p95=${res.p95RelocMs.toFixed(2)} ms | ` +
      `Track x${res.trackCycles}: avg=${res.avgTrackMs.toFixed(2)} ms | Mem delta: ${memStr}` +
      (res.error ? `<br/><span style="color:#f87171;">Error: ${res.error}</span>` : '');
  }
}
