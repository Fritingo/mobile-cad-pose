import type { EffectiveLayoutMode, LayoutPreference } from './layoutMode';
import { DEMO_YOUTUBE_URL, TARGET_MODEL_PRESETS } from './presets';
import type { OverlayVisibility } from './renderer';
import type { AutotestResult, CameraIntrinsics, TrackingState, UnitScale } from './types';

export type InputSource = 'demo' | 'camera' | 'upload_video';

export type UnitScaleChoice = 'auto' | UnitScale;

export interface OverlayToggleState extends OverlayVisibility {
  points: boolean;
  roi: boolean;
}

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
  onLayoutPreferenceChange: (pref: LayoutPreference) => void;
  onOverlayToggleChange: (next: Partial<OverlayToggleState>) => void;
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

function setAngleBar(el: HTMLElement, deg: number): void {
  const clamped = Math.max(-180, Math.min(180, deg));
  const pct = (Math.abs(clamped) / 180) * 50;
  el.style.width = `${Math.max(1.5, pct).toFixed(2)}%`;
  el.style.left = clamped >= 0 ? '50%' : `${(50 - pct).toFixed(2)}%`;
}

export class PoseHud {
  private root: HTMLElement;
  private roiBox: HTMLElement;
  private noticeEl: HTMLElement;
  private noticeTextEl: HTMLElement;
  private autotestEl: HTMLElement;

  // Desktop + shared state elements
  private stateEls: NodeListOf<HTMLElement>;
  private statusEls: NodeListOf<HTMLElement>;
  private bboxEls: NodeListOf<HTMLElement>;
  private metricVitEls: NodeListOf<HTMLElement>;
  private metricTrkEls: NodeListOf<HTMLElement>;
  private metricInlierEls: NodeListOf<HTMLElement>;
  private metricEngineEls: NodeListOf<HTMLElement>;

  private presetSelects: NodeListOf<HTMLSelectElement>;
  private unitSelects: NodeListOf<HTMLSelectElement>;
  private tabButtons: NodeListOf<HTMLButtonElement>;
  private layoutButtons: NodeListOf<HTMLButtonElement>;
  private speedButtons: NodeListOf<HTMLButtonElement>;
  private overlayButtons: NodeListOf<HTMLButtonElement>;

  private videoBarDesktop: HTMLElement;
  private playBtns: NodeListOf<HTMLButtonElement>;
  private seekInputs: NodeListOf<HTMLInputElement>;
  private timeEls: NodeListOf<HTMLElement>;

  private fxInputs: NodeListOf<HTMLInputElement>;
  private fyInputs: NodeListOf<HTMLInputElement>;
  private cxInputs: NodeListOf<HTMLInputElement>;
  private cyInputs: NodeListOf<HTMLInputElement>;

  private pitchValEls: NodeListOf<HTMLElement>;
  private yawValEls: NodeListOf<HTMLElement>;
  private rollValEls: NodeListOf<HTMLElement>;
  private pitchBarEls: NodeListOf<HTMLElement>;
  private yawBarEls: NodeListOf<HTMLElement>;
  private rollBarEls: NodeListOf<HTMLElement>;
  private transEls: NodeListOf<HTMLElement>;

  // Mobile elements
  private mobileModelEl: HTMLElement;
  private mobileAngleStrip: HTMLElement;
  private mobileModeToggleBtn: HTMLButtonElement;
  private mobileSheetToggleBtn: HTMLButtonElement;
  private sheetBackdrop: HTMLElement;
  private mobileSheet: HTMLElement;
  private collapseBtn: HTMLButtonElement;

  private isSeeking = false;
  private hudCollapsed = false;
  private sheetOpen = false;
  private effectiveLayout: EffectiveLayoutMode = 'desktop';
  private overlayState: OverlayToggleState = {
    hologram: true,
    edges: true,
    brackets: true,
    axes: true,
    points: true,
    roi: true,
  };

  // Dirty-check caches to prevent redundant 60Hz DOM mutations
  private lastState: TrackingState | null = null;
  private lastMetricsSig = '';
  private lastAnglesSig = '';
  private lastVideoSig = '';

  constructor(root: HTMLElement, callbacks: HudCallbacks) {
    this.root = root;
    const presetOptions = TARGET_MODEL_PRESETS.map(
      (p) => `<option value="${p.id}">${p.label}</option>`,
    ).join('');

    this.root.innerHTML = /* html */ `
      <div id="roi-guide" class="roi-guide" data-tracking="false" data-hidden="false"></div>

      <div id="hud-notice" class="hud-notice hud-interactive" role="status" aria-live="polite" data-visible="false">
        <span id="hud-notice-text"></span>
        <button id="hud-notice-dismiss" class="hud-notice-dismiss" type="button" aria-label="關閉提示">✕</button>
      </div>

      <!-- Hidden file inputs shared by Desktop & Mobile -->
      <input id="hud-video-input" type="file" accept="video/*" style="display:none;" />
      <input id="hud-glb-input" type="file" accept=".glb,.gltf" style="display:none;" />

      <!-- ==================== DESKTOP HUD ==================== -->
      <div class="hud-desktop-top" data-testid="desktop-hud">
        <!-- Left column: Source switcher + Status/Telemetry -->
        <div class="hud-col-left">
          <div class="hud-panel hud-interactive">
            <div class="hud-top-row" style="margin-bottom:8px;">
              <span class="hud-brand">CAD 6-DoF Pose</span>
              <div class="hud-segmented" role="group" aria-label="介面模式切換">
                <button data-layout-pref="auto" class="hud-seg-btn hud-layout-btn" type="button" aria-pressed="true">自動</button>
                <button data-layout-pref="desktop" class="hud-seg-btn hud-layout-btn" type="button" aria-pressed="false">電腦</button>
                <button data-layout-pref="mobile" class="hud-seg-btn hud-layout-btn" type="button" aria-pressed="false">手機</button>
              </div>
            </div>

            <div class="hud-segmented" style="width:100%;" role="tablist" aria-label="影像來源">
              <button data-source="demo" class="hud-seg-btn hud-tab-btn" style="flex:1;" type="button" aria-pressed="true">PS5 示範影片</button>
              <button data-source="camera" class="hud-seg-btn hud-tab-btn" style="flex:1;" type="button" aria-pressed="false">即時相機</button>
              <button data-source="upload_video" class="hud-seg-btn hud-tab-btn" style="flex:1;" type="button" aria-pressed="false">上傳影片</button>
            </div>
          </div>

          <div class="hud-panel hud-interactive">
            <div class="hud-state-line">
              <span class="hud-state-text" data-state="INIT">INIT</span>
              <span class="hud-sep" aria-hidden="true">·</span>
              <span class="hud-status-text">Initializing...</span>
            </div>

            <div class="hud-metrics-grid mono-num">
              <div class="hud-metric-item"><span class="hud-metric-label">ViT</span><span class="metric-vit">-- ms</span></div>
              <div class="hud-metric-item"><span class="hud-metric-label">Track</span><span class="metric-trk">-- ms</span></div>
              <div class="hud-metric-item"><span class="hud-metric-label">Inliers</span><span class="metric-inliers">-- (--%)</span></div>
              <div class="hud-metric-item"><span class="hud-metric-label">Engine</span><span class="metric-engine">--</span></div>
            </div>

            <div class="hud-meta-footer">
              <span class="hud-bbox-text mono-num">BBox: --</span>
              <a href="${DEMO_YOUTUBE_URL}" target="_blank" rel="noopener noreferrer" class="hud-link">示範來源 ↗</a>
            </div>
          </div>
        </div>

        <!-- Right column: Target Model + Overlay Toggles + Pose Angles -->
        <div class="hud-col-right">
          <div class="hud-panel hud-interactive" style="display:flex; flex-direction:column; gap:8px;">
            <label class="hud-field">
              <span class="hud-label">3D 目標模型 (Preset)</span>
              <select class="hud-select hud-preset-select" aria-label="選擇 3D 目標模型">
                ${presetOptions}
              </select>
            </label>

            <button type="button" class="hud-file-btn hud-glb-trigger">上傳自訂模型 (.glb / .gltf)</button>

            <label class="hud-field-inline">
              <span class="hud-label">單位比例 (Unit)</span>
              <select class="hud-select hud-select-compact hud-unit-select" aria-label="模型單位比例">
                <option value="auto" selected>Auto</option>
                <option value="m">m</option>
                <option value="cm">cm</option>
                <option value="mm">mm</option>
              </select>
            </label>

            <div class="hud-toggle-row" role="group" aria-label="AR 圖層開關">
              <button type="button" class="hud-toggle-chip hud-overlay-btn" data-overlay="hologram" aria-pressed="true">全息模型</button>
              <button type="button" class="hud-toggle-chip hud-overlay-btn" data-overlay="edges" aria-pressed="true">邊線框</button>
              <button type="button" class="hud-toggle-chip hud-overlay-btn" data-overlay="points" aria-pressed="true">光流點</button>
              <button type="button" class="hud-toggle-chip hud-overlay-btn" data-overlay="roi" aria-pressed="true">ROI 框</button>
            </div>

            <details class="hud-details">
              <summary><span>相機內參校正 (Calibration)</span><span aria-hidden="true">▾</span></summary>
              <div class="hud-cal-grid">
                <label class="hud-cal-cell">fx <input class="hud-input-num cal-fx" type="number" step="1" /></label>
                <label class="hud-cal-cell">fy <input class="hud-input-num cal-fy" type="number" step="1" /></label>
                <label class="hud-cal-cell">cx <input class="hud-input-num cal-cx" type="number" step="1" /></label>
                <label class="hud-cal-cell">cy <input class="hud-input-num cal-cy" type="number" step="1" /></label>
              </div>
              <div class="hud-btn-row">
                <button type="button" class="hud-btn hud-btn-primary cal-apply-btn">套用</button>
                <button type="button" class="hud-btn hud-btn-secondary cal-reset-btn">自動</button>
              </div>
            </details>
          </div>

          <!-- Pose Angle Panel -->
          <div class="hud-panel hud-interactive">
            <div class="hud-angles-header">
              <span class="hud-angles-title">姿態角度 (Pose Angles)</span>
              <span class="hud-angles-order mono-num">YXZ</span>
            </div>

            <div class="hud-angle-list mono-num">
              <div>
                <div class="hud-angle-row"><span>Pitch 俯仰</span><span class="ang-pitch">+0.0°</span></div>
                <div class="hud-angle-track"><div class="hud-angle-center"></div><div class="hud-angle-bar hud-angle-bar-pitch bar-pitch"></div></div>
              </div>
              <div>
                <div class="hud-angle-row"><span>Yaw 偏航</span><span class="ang-yaw">+0.0°</span></div>
                <div class="hud-angle-track"><div class="hud-angle-center"></div><div class="hud-angle-bar hud-angle-bar-yaw bar-yaw"></div></div>
              </div>
              <div>
                <div class="hud-angle-row"><span>Roll 翻滾</span><span class="ang-roll">+0.0°</span></div>
                <div class="hud-angle-track"><div class="hud-angle-center"></div><div class="hud-angle-bar hud-angle-bar-roll bar-roll"></div></div>
              </div>
            </div>

            <div class="hud-trans-readout mono-num pose-trans">X 0.0 · Y 0.0 · Z 0.0 cm</div>

            <div class="hud-btn-row">
              <button type="button" class="hud-btn hud-btn-primary btn-zero-pose">歸零角度</button>
              <button type="button" class="hud-btn hud-btn-secondary btn-reset-zero">重置</button>
            </div>
          </div>
        </div>
      </div>

      <!-- Desktop Bottom Playback Dock -->
      <div class="hud-dock-wrap">
        <button id="hud-collapse-btn" class="hud-collapse-btn hud-interactive" type="button" aria-expanded="true">▾ 隱藏控制列 (H)</button>
        <div id="hud-video-bar" class="hud-video-bar hud-interactive">
          <button type="button" class="hud-btn hud-btn-primary vid-play-btn" style="flex:0 0 auto; min-width:60px;">暫停</button>
          <input class="hud-seek vid-seek" type="range" min="0" max="100" step="0.05" value="0" aria-label="影片時間軸" />
          <span class="hud-time mono-num vid-time">0:00 / 0:00</span>
          <div class="hud-speed-group" role="group" aria-label="播放速度">
            <button data-rate="0.25" class="hud-speed-btn" type="button" aria-pressed="false">0.25x</button>
            <button data-rate="0.5" class="hud-speed-btn" type="button" aria-pressed="false">0.5x</button>
            <button data-rate="1" class="hud-speed-btn" type="button" aria-pressed="true">1x</button>
          </div>
          <button type="button" class="hud-btn hud-btn-teal btn-reloc-now" style="flex:0 0 auto;">立即重定位</button>
        </div>
      </div>

      <!-- ==================== MOBILE HUD ==================== -->
      <header class="hud-mobile-top" data-testid="mobile-hud">
        <div class="hud-mobile-top-info">
          <span class="hud-state-text" data-state="INIT">INIT</span>
          <span class="hud-sep" aria-hidden="true">·</span>
          <span id="hud-mobile-model" class="hud-mobile-model-name">PS5 DualSense 搖桿</span>
        </div>
        <div class="hud-mobile-top-actions">
          <button id="hud-mobile-to-desktop" class="hud-mobile-icon-btn" type="button" aria-label="切換為電腦模式">電腦</button>
          <button id="hud-mobile-sheet-open" class="hud-mobile-icon-btn" type="button" aria-expanded="false" aria-controls="hud-mobile-sheet">設定</button>
        </div>
      </header>

      <div id="hud-mobile-angle-strip" class="hud-mobile-angle-strip mono-num" aria-live="off">
        <span>P <strong class="ang-pitch">+0.0°</strong></span>
        <span>Y <strong class="ang-yaw">+0.0°</strong></span>
        <span>R <strong class="ang-roll">+0.0°</strong></span>
      </div>

      <div id="hud-mobile-bottom" class="hud-mobile-bottom">
        <button type="button" class="hud-mobile-action-btn hud-btn-primary vid-play-btn" aria-label="播放或暫停">暫停</button>
        <input class="hud-seek vid-seek" type="range" min="0" max="100" step="0.05" value="0" aria-label="影片進度" />
        <span class="hud-time mono-num vid-time" style="min-width:62px; font-size:10px;">0:00 / 0:00</span>
        <button type="button" class="hud-mobile-action-btn hud-btn-teal btn-reloc-now" aria-label="立即重定位">重定位</button>
      </div>

      <div id="hud-sheet-backdrop" class="hud-sheet-backdrop" data-open="false"></div>

      <section id="hud-mobile-sheet" class="hud-mobile-sheet" role="dialog" aria-modal="true" aria-label="行動端控制面板" data-open="false">
        <div class="hud-sheet-handle" aria-hidden="true"></div>
        <div class="hud-sheet-header">
          <span class="hud-sheet-title">追蹤與模型設定</span>
          <button id="hud-mobile-sheet-close" class="hud-mobile-icon-btn" type="button" aria-label="關閉設定面板">完成</button>
        </div>

        <div class="hud-sheet-body">
          <div class="hud-sheet-section">
            <span class="hud-sheet-section-title">介面模式</span>
            <div class="hud-segmented" style="width:100%;" role="group" aria-label="手機版介面模式切換">
              <button data-layout-pref="auto" class="hud-seg-btn hud-layout-btn" style="flex:1; min-height:40px;" type="button" aria-pressed="true">自動偵測</button>
              <button data-layout-pref="desktop" class="hud-seg-btn hud-layout-btn" style="flex:1; min-height:40px;" type="button" aria-pressed="false">電腦模式</button>
              <button data-layout-pref="mobile" class="hud-seg-btn hud-layout-btn" style="flex:1; min-height:40px;" type="button" aria-pressed="false">手機模式</button>
            </div>
          </div>

          <div class="hud-sheet-section">
            <span class="hud-sheet-section-title">影像來源</span>
            <div class="hud-segmented" style="width:100%;" role="tablist" aria-label="手機版影像來源">
              <button data-source="demo" class="hud-seg-btn hud-tab-btn" style="flex:1; min-height:40px;" type="button" aria-pressed="true">PS5 示範</button>
              <button data-source="camera" class="hud-seg-btn hud-tab-btn" style="flex:1; min-height:40px;" type="button" aria-pressed="false">即時相機</button>
              <button data-source="upload_video" class="hud-seg-btn hud-tab-btn" style="flex:1; min-height:40px;" type="button" aria-pressed="false">上傳影片</button>
            </div>
          </div>

          <div class="hud-sheet-section">
            <span class="hud-sheet-section-title">3D 目標模型與圖層</span>
            <select class="hud-select hud-preset-select" style="min-height:42px;" aria-label="選擇預設模型">
              ${presetOptions}
            </select>
            <button type="button" class="hud-file-btn hud-glb-trigger" style="min-height:42px;">上傳自訂模型 (.glb / .gltf)</button>
            <label class="hud-field-inline">
              <span class="hud-label">單位比例 (Unit)</span>
              <select class="hud-select hud-select-compact hud-unit-select" style="min-height:38px;" aria-label="手機版單位比例">
                <option value="auto" selected>Auto</option>
                <option value="m">m</option>
                <option value="cm">cm</option>
                <option value="mm">mm</option>
              </select>
            </label>
            <div class="hud-toggle-row">
              <button type="button" class="hud-toggle-chip hud-overlay-btn" style="min-height:40px;" data-overlay="hologram" aria-pressed="true">全息模型</button>
              <button type="button" class="hud-toggle-chip hud-overlay-btn" style="min-height:40px;" data-overlay="edges" aria-pressed="true">邊線框</button>
              <button type="button" class="hud-toggle-chip hud-overlay-btn" style="min-height:40px;" data-overlay="points" aria-pressed="true">光流點</button>
              <button type="button" class="hud-toggle-chip hud-overlay-btn" style="min-height:40px;" data-overlay="roi" aria-pressed="true">ROI 框</button>
            </div>
          </div>

          <div class="hud-sheet-section">
            <div class="hud-angles-header" style="margin-bottom:0;">
              <span class="hud-sheet-section-title">姿態角度與歸零</span>
              <span class="hud-angles-order mono-num">YXZ</span>
            </div>
            <div class="hud-angle-list mono-num">
              <div>
                <div class="hud-angle-row"><span>Pitch 俯仰</span><span class="ang-pitch">+0.0°</span></div>
                <div class="hud-angle-track"><div class="hud-angle-center"></div><div class="hud-angle-bar hud-angle-bar-pitch bar-pitch"></div></div>
              </div>
              <div>
                <div class="hud-angle-row"><span>Yaw 偏航</span><span class="ang-yaw">+0.0°</span></div>
                <div class="hud-angle-track"><div class="hud-angle-center"></div><div class="hud-angle-bar hud-angle-bar-yaw bar-yaw"></div></div>
              </div>
              <div>
                <div class="hud-angle-row"><span>Roll 翻滾</span><span class="ang-roll">+0.0°</span></div>
                <div class="hud-angle-track"><div class="hud-angle-center"></div><div class="hud-angle-bar hud-angle-bar-roll bar-roll"></div></div>
              </div>
            </div>
            <div class="hud-trans-readout mono-num pose-trans">X 0.0 · Y 0.0 · Z 0.0 cm</div>
            <div class="hud-btn-row">
              <button type="button" class="hud-btn hud-btn-primary btn-zero-pose" style="min-height:42px;">歸零角度</button>
              <button type="button" class="hud-btn hud-btn-secondary btn-reset-zero" style="min-height:42px;">重置</button>
            </div>
          </div>

          <div class="hud-sheet-section">
            <span class="hud-sheet-section-title">播放速度</span>
            <div class="hud-speed-group" style="width:100%;">
              <button data-rate="0.25" class="hud-speed-btn" style="flex:1; min-height:40px;" type="button" aria-pressed="false">0.25x</button>
              <button data-rate="0.5" class="hud-speed-btn" style="flex:1; min-height:40px;" type="button" aria-pressed="false">0.5x</button>
              <button data-rate="1" class="hud-speed-btn" style="flex:1; min-height:40px;" type="button" aria-pressed="true">1x</button>
            </div>
          </div>

          <div class="hud-sheet-section">
            <span class="hud-sheet-section-title">引擎狀態與校正</span>
            <div class="hud-state-line">
              <span class="hud-state-text" data-state="INIT">INIT</span>
              <span class="hud-sep" aria-hidden="true">·</span>
              <span class="hud-status-text">Initializing...</span>
            </div>
            <div class="hud-metrics-grid mono-num">
              <div class="hud-metric-item"><span class="hud-metric-label">ViT</span><span class="metric-vit">-- ms</span></div>
              <div class="hud-metric-item"><span class="hud-metric-label">Track</span><span class="metric-trk">-- ms</span></div>
              <div class="hud-metric-item"><span class="hud-metric-label">Inliers</span><span class="metric-inliers">-- (--%)</span></div>
              <div class="hud-metric-item"><span class="hud-metric-label">Engine</span><span class="metric-engine">--</span></div>
            </div>
            <div class="hud-bbox-text mono-num" style="font-size:11px; color:var(--text-muted);">BBox: --</div>

            <details class="hud-details">
              <summary><span>相機內參校正 (Calibration)</span><span aria-hidden="true">▾</span></summary>
              <div class="hud-cal-grid">
                <label class="hud-cal-cell">fx <input class="hud-input-num cal-fx" type="number" step="1" /></label>
                <label class="hud-cal-cell">fy <input class="hud-input-num cal-fy" type="number" step="1" /></label>
                <label class="hud-cal-cell">cx <input class="hud-input-num cal-cx" type="number" step="1" /></label>
                <label class="hud-cal-cell">cy <input class="hud-input-num cal-cy" type="number" step="1" /></label>
              </div>
              <div class="hud-btn-row">
                <button type="button" class="hud-btn hud-btn-primary cal-apply-btn" style="min-height:40px;">套用</button>
                <button type="button" class="hud-btn hud-btn-secondary cal-reset-btn" style="min-height:40px;">自動</button>
              </div>
            </details>
          </div>
        </div>
      </section>

      <div id="hud-autotest" class="hud-autotest"></div>
    `;

    // Query references
    this.roiBox = this.root.querySelector('#roi-guide')!;
    this.noticeEl = this.root.querySelector('#hud-notice')!;
    this.noticeTextEl = this.root.querySelector('#hud-notice-text')!;
    this.autotestEl = this.root.querySelector('#hud-autotest')!;

    this.stateEls = this.root.querySelectorAll('.hud-state-text');
    this.statusEls = this.root.querySelectorAll('.hud-status-text');
    this.bboxEls = this.root.querySelectorAll('.hud-bbox-text');
    this.metricVitEls = this.root.querySelectorAll('.metric-vit');
    this.metricTrkEls = this.root.querySelectorAll('.metric-trk');
    this.metricInlierEls = this.root.querySelectorAll('.metric-inliers');
    this.metricEngineEls = this.root.querySelectorAll('.metric-engine');

    this.presetSelects = this.root.querySelectorAll('.hud-preset-select');
    this.unitSelects = this.root.querySelectorAll('.hud-unit-select');
    this.tabButtons = this.root.querySelectorAll('.hud-tab-btn');
    this.layoutButtons = this.root.querySelectorAll('.hud-layout-btn');
    this.speedButtons = this.root.querySelectorAll('.hud-speed-btn');
    this.overlayButtons = this.root.querySelectorAll('.hud-overlay-btn');

    this.videoBarDesktop = this.root.querySelector('#hud-video-bar')!;
    this.playBtns = this.root.querySelectorAll('.vid-play-btn');
    this.seekInputs = this.root.querySelectorAll('.vid-seek');
    this.timeEls = this.root.querySelectorAll('.vid-time');

    this.fxInputs = this.root.querySelectorAll('.cal-fx');
    this.fyInputs = this.root.querySelectorAll('.cal-fy');
    this.cxInputs = this.root.querySelectorAll('.cal-cx');
    this.cyInputs = this.root.querySelectorAll('.cal-cy');

    this.pitchValEls = this.root.querySelectorAll('.ang-pitch');
    this.yawValEls = this.root.querySelectorAll('.ang-yaw');
    this.rollValEls = this.root.querySelectorAll('.ang-roll');
    this.pitchBarEls = this.root.querySelectorAll('.bar-pitch');
    this.yawBarEls = this.root.querySelectorAll('.bar-yaw');
    this.rollBarEls = this.root.querySelectorAll('.bar-roll');
    this.transEls = this.root.querySelectorAll('.pose-trans');

    this.mobileModelEl = this.root.querySelector('#hud-mobile-model')!;
    this.mobileAngleStrip = this.root.querySelector('#hud-mobile-angle-strip')!;
    this.mobileModeToggleBtn = this.root.querySelector('#hud-mobile-to-desktop')!;
    this.mobileSheetToggleBtn = this.root.querySelector('#hud-mobile-sheet-open')!;
    this.sheetBackdrop = this.root.querySelector('#hud-sheet-backdrop')!;
    this.mobileSheet = this.root.querySelector('#hud-mobile-sheet')!;
    this.collapseBtn = this.root.querySelector('#hud-collapse-btn')!;

    this.bindEvents(callbacks);
  }

  private bindEvents(callbacks: HudCallbacks): void {
    const videoInput = this.root.querySelector('#hud-video-input') as HTMLInputElement;
    videoInput.addEventListener('change', () => {
      const file = videoInput.files?.[0];
      if (file) callbacks.onVideoUpload(file);
    });

    const glbInput = this.root.querySelector('#hud-glb-input') as HTMLInputElement;
    glbInput.addEventListener('change', () => {
      const file = glbInput.files?.[0];
      if (file) callbacks.onGlbUpload(file);
    });

    this.root.querySelectorAll('.hud-glb-trigger').forEach((btn) => {
      btn.addEventListener('click', () => glbInput.click());
    });

    this.root.querySelector('#hud-notice-dismiss')?.addEventListener('click', () => {
      this.noticeEl.dataset.visible = 'false';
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

    this.layoutButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const pref = btn.dataset.layoutPref as LayoutPreference;
        callbacks.onLayoutPreferenceChange(pref);
      });
    });

    this.mobileModeToggleBtn.addEventListener('click', () => {
      callbacks.onLayoutPreferenceChange(this.effectiveLayout === 'mobile' ? 'desktop' : 'mobile');
    });

    this.mobileSheetToggleBtn.addEventListener('click', () => {
      this.setMobileSheetOpen(!this.sheetOpen);
    });

    this.root.querySelector('#hud-mobile-sheet-close')?.addEventListener('click', () => {
      this.setMobileSheetOpen(false);
    });

    this.sheetBackdrop.addEventListener('click', () => {
      this.setMobileSheetOpen(false);
    });

    this.collapseBtn.addEventListener('click', () => {
      this.setHudCollapsed(!this.hudCollapsed);
    });

    this.presetSelects.forEach((sel) => {
      sel.addEventListener('change', () => {
        const val = sel.value;
        this.setSelectedPreset(val);
        callbacks.onPresetSelect(val);
      });
    });

    this.unitSelects.forEach((sel) => {
      sel.addEventListener('change', () => {
        const val = sel.value as UnitScaleChoice;
        this.unitSelects.forEach((other) => {
          if (other !== sel) other.value = val;
        });
        callbacks.onUnitScaleChange(val);
      });
    });

    this.overlayButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.overlay as keyof OverlayToggleState;
        const nextVal = !this.overlayState[key];
        this.overlayState[key] = nextVal;
        this.overlayButtons.forEach((other) => {
          if (other.dataset.overlay === key) {
            other.setAttribute('aria-pressed', String(nextVal));
          }
        });
        if (key === 'roi') {
          this.roiBox.dataset.hidden = String(!nextVal);
        }
        callbacks.onOverlayToggleChange({ [key]: nextVal });
      });
    });

    this.root.querySelectorAll('.cal-apply-btn').forEach((btn, idx) => {
      btn.addEventListener('click', () => {
        const fx = Number(this.fxInputs[idx]?.value);
        const fy = Number(this.fyInputs[idx]?.value);
        const cx = Number(this.cxInputs[idx]?.value);
        const cy = Number(this.cyInputs[idx]?.value);
        if (
          Number.isFinite(fx) &&
          Number.isFinite(fy) &&
          Number.isFinite(cx) &&
          Number.isFinite(cy) &&
          fx > 0 &&
          fy > 0
        ) {
          this.syncCalInputs(fx, fy, cx, cy);
          callbacks.onIntrinsicsOverride({ fx, fy, cx, cy });
        }
      });
    });

    this.root.querySelectorAll('.cal-reset-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        callbacks.onIntrinsicsOverride(null);
      });
    });

    this.root.querySelectorAll('.btn-zero-pose').forEach((btn) => {
      btn.addEventListener('click', () => callbacks.onZeroPose());
    });

    this.root.querySelectorAll('.btn-reset-zero').forEach((btn) => {
      btn.addEventListener('click', () => callbacks.onResetZeroPose());
    });

    this.playBtns.forEach((btn) => {
      btn.addEventListener('click', () => callbacks.onTogglePlay());
    });

    this.seekInputs.forEach((input) => {
      input.addEventListener('pointerdown', () => {
        this.isSeeking = true;
      });
      input.addEventListener('pointerup', () => {
        this.isSeeking = false;
        callbacks.onSeek(Number(input.value));
      });
      input.addEventListener('change', () => {
        this.isSeeking = false;
        callbacks.onSeek(Number(input.value));
      });
    });

    this.speedButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        const rate = Number(btn.dataset.rate);
        this.speedButtons.forEach((b) => {
          b.setAttribute('aria-pressed', String(Number(b.dataset.rate) === rate));
        });
        callbacks.onPlaybackRateChange(rate);
      });
    });

    this.root.querySelectorAll('.btn-reloc-now').forEach((btn) => {
      btn.addEventListener('click', () => callbacks.onForceRelocalize());
    });
  }

  private syncCalInputs(fx: number, fy: number, cx: number, cy: number): void {
    this.fxInputs.forEach((el) => {
      el.value = fx.toFixed(1);
    });
    this.fyInputs.forEach((el) => {
      el.value = fy.toFixed(1);
    });
    this.cxInputs.forEach((el) => {
      el.value = cx.toFixed(1);
    });
    this.cyInputs.forEach((el) => {
      el.value = cy.toFixed(1);
    });
  }

  setLayoutState(pref: LayoutPreference, effective: EffectiveLayoutMode): void {
    this.effectiveLayout = effective;
    document.body.dataset.layout = effective;
    document.body.dataset.layoutPref = pref;

    this.layoutButtons.forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.layoutPref === pref));
    });
    if (effective === 'desktop' && this.sheetOpen) {
      this.setMobileSheetOpen(false);
    }
  }

  setHudCollapsed(collapsed: boolean): void {
    this.hudCollapsed = collapsed;
    document.body.dataset.hudCollapsed = String(collapsed);
    this.collapseBtn.setAttribute('aria-expanded', String(!collapsed));
    this.collapseBtn.textContent = collapsed ? '▴ 顯示控制列 (H)' : '▾ 隱藏控制列 (H)';
  }

  toggleHudCollapsed(): void {
    if (this.effectiveLayout === 'desktop') {
      this.setHudCollapsed(!this.hudCollapsed);
    }
  }

  setMobileSheetOpen(open: boolean): void {
    this.sheetOpen = open;
    this.mobileSheet.dataset.open = String(open);
    this.sheetBackdrop.dataset.open = String(open);
    this.mobileSheetToggleBtn.setAttribute('aria-expanded', String(open));
  }

  setActiveSource(src: InputSource): void {
    this.tabButtons.forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.source === src));
    });
    const isCamera = src === 'camera';
    this.videoBarDesktop.style.display = isCamera ? 'none' : 'flex';
    const mobileSeek = this.root.querySelector('#hud-mobile-bottom .vid-seek') as HTMLElement | null;
    const mobilePlay = this.root.querySelector('#hud-mobile-bottom .vid-play-btn') as HTMLElement | null;
    const mobileTime = this.root.querySelector('#hud-mobile-bottom .vid-time') as HTMLElement | null;
    if (mobileSeek) mobileSeek.style.display = isCamera ? 'none' : 'block';
    if (mobilePlay) mobilePlay.style.display = isCamera ? 'none' : 'inline-flex';
    if (mobileTime) mobileTime.style.display = isCamera ? 'none' : 'inline';
  }

  setSelectedPreset(presetId: string): void {
    this.presetSelects.forEach((sel) => {
      sel.value = presetId;
    });
    const found = TARGET_MODEL_PRESETS.find((p) => p.id === presetId);
    if (found) {
      this.mobileModelEl.textContent = found.label;
    }
  }

  setActiveModelLabel(label: string): void {
    this.mobileModelEl.textContent = label;
  }

  getRoiRect(): DOMRect {
    return this.roiBox.getBoundingClientRect();
  }

  setRoiSize(px: number): void {
    const size = `${Math.max(40, Math.round(px))}px`;
    this.roiBox.style.width = size;
    this.roiBox.style.height = size;
  }

  showMockWarning(_initError?: string): void {
    this.noticeEl.dataset.tone = 'sim';
    this.noticeEl.dataset.visible = 'true';
    this.noticeTextEl.textContent =
      '預覽模擬模式：未載入本機 WASM 權重，目前顯示即時 6-DoF 預覽姿態。';
  }

  showCpuBackendNotice(backendInfo?: string): void {
    this.noticeEl.dataset.tone = 'cpu';
    this.noticeEl.dataset.visible = 'true';
    this.noticeTextEl.textContent = backendInfo
      ? `WASM SIMD CPU — WebGPU 不可用，已自動切換真實 CPU 推論 (${backendInfo})`
      : 'WASM SIMD CPU — WebGPU 不可用，已自動切換真實 CPU 推論';
  }

  setTrackingVisualState(state: TrackingState): void {
    if (state === this.lastState) return;
    this.lastState = state;
    document.body.dataset.state = state;
    const isTracking = state === 'TRACKING';
    this.roiBox.dataset.tracking = String(isTracking);
    this.mobileAngleStrip.style.opacity = isTracking ? '1' : '0.45';
    this.stateEls.forEach((el) => {
      el.textContent = state;
      el.dataset.state = state;
    });
  }

  setStatus(text: string): void {
    this.statusEls.forEach((el) => {
      el.textContent = text;
    });
  }

  setBbox(dx: number, dy: number, dz: number): void {
    const str = `BBox ${dx.toFixed(2)}×${dy.toFixed(2)}×${dz.toFixed(2)} m`;
    this.bboxEls.forEach((el) => {
      el.textContent = str;
    });
  }

  setDefaultIntrinsics(intrinsics: CameraIntrinsics): void {
    if (!this.fxInputs[0]?.value) {
      this.syncCalInputs(intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy);
    }
  }

  updateVideoState(currentTime: number, duration: number, paused: boolean): void {
    const curSec = Math.floor(currentTime * 4);
    const durSec = Number.isFinite(duration) ? Math.floor(duration) : 0;
    const sig = `${curSec}|${durSec}|${paused}`;
    if (sig === this.lastVideoSig) return;
    this.lastVideoSig = sig;

    const playLabel = paused ? '播放' : '暫停';
    this.playBtns.forEach((btn) => {
      btn.textContent = playLabel;
    });

    const timeLabel =
      Number.isFinite(duration) && duration > 0
        ? `${formatTime(currentTime)} / ${formatTime(duration)}`
        : `${formatTime(currentTime)} / 0:00`;

    this.timeEls.forEach((el) => {
      el.textContent = timeLabel;
    });

    if (Number.isFinite(duration) && duration > 0) {
      const durStr = String(duration);
      const curStr = String(currentTime);
      this.seekInputs.forEach((inp) => {
        if (inp.max !== durStr) inp.max = durStr;
        if (!this.isSeeking) inp.value = curStr;
      });
    }
  }

  updatePoseAngles(pitchDeg: number, yawDeg: number, rollDeg: number, tGl: readonly number[]): void {
    const pStr = `${pitchDeg >= 0 ? '+' : ''}${pitchDeg.toFixed(1)}°`;
    const yStr = `${yawDeg >= 0 ? '+' : ''}${yawDeg.toFixed(1)}°`;
    const rStr = `${rollDeg >= 0 ? '+' : ''}${rollDeg.toFixed(1)}°`;
    const tx = ((tGl[0] ?? 0) * 100).toFixed(1);
    const ty = ((tGl[1] ?? 0) * 100).toFixed(1);
    const tz = ((tGl[2] ?? 0) * 100).toFixed(1);
    const sig = `${pStr}|${yStr}|${rStr}|${tx}|${ty}|${tz}`;
    if (sig === this.lastAnglesSig) return;
    this.lastAnglesSig = sig;

    this.pitchValEls.forEach((el) => {
      el.textContent = pStr;
    });
    this.yawValEls.forEach((el) => {
      el.textContent = yStr;
    });
    this.rollValEls.forEach((el) => {
      el.textContent = rStr;
    });
    this.pitchBarEls.forEach((el) => setAngleBar(el, pitchDeg));
    this.yawBarEls.forEach((el) => setAngleBar(el, yawDeg));
    this.rollBarEls.forEach((el) => setAngleBar(el, rollDeg));

    const transStr = `X ${tx} · Y ${ty} · Z ${tz} cm`;
    this.transEls.forEach((el) => {
      el.textContent = transStr;
    });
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
    this.setTrackingVisualState(opts.state);

    const vitStr = `${opts.vitMs.toFixed(1)} ms`;
    const trkStr = `${opts.trackMs.toFixed(1)} ms`;
    const pct = Math.round(opts.inlierRatio * 100);
    const inlierStr = `${opts.inliers} (${pct}%)`;
    const engineLabel =
      opts.precision === 'mock' ? `sim · ${opts.templateCount}v` : `${opts.precision} · ${opts.templateCount}v`;

    const sig = `${vitStr}|${trkStr}|${inlierStr}|${engineLabel}`;
    if (sig === this.lastMetricsSig) return;
    this.lastMetricsSig = sig;

    this.metricVitEls.forEach((el) => {
      el.textContent = vitStr;
    });
    this.metricTrkEls.forEach((el) => {
      el.textContent = trkStr;
    });
    this.metricInlierEls.forEach((el) => {
      el.textContent = inlierStr;
    });
    this.metricEngineEls.forEach((el) => {
      el.textContent = engineLabel;
    });
  }

  showAutotestResult(res: AutotestResult): void {
    this.autotestEl.style.display = 'block';
    const memStr =
      res.memoryDeltaBytes !== null
        ? `${(res.memoryDeltaBytes / (1024 * 1024)).toFixed(2)} MB`
        : 'n/a';
    this.autotestEl.textContent =
      `AUTOTEST ${res.passed ? 'PASS' : 'FAIL'} ` +
      `(precision=${res.precision}, mock=${res.usingMock}) | ` +
      `Templates: ${res.templateCount} (${res.templateBuildMs.toFixed(1)} ms) | ` +
      `Console errors: ${res.consoleErrors} | ` +
      `Reloc x${res.relocCycles}: avg=${res.avgRelocMs.toFixed(2)} ms, p95=${res.p95RelocMs.toFixed(2)} ms | ` +
      `Track x${res.trackCycles}: avg=${res.avgTrackMs.toFixed(2)} ms | Mem delta: ${memStr}` +
      (res.error ? ` | Error: ${res.error}` : '');
  }
}
