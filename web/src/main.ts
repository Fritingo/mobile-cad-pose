import './styles.css';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { extractEulerDegrees } from './coords';
import type { EulerDegrees } from './coords';
import { PoseHud } from './hud';
import type { InputSource, UnitScaleChoice } from './hud';
import { sha256Hex } from './indexedDbCache';
import { parseLayoutPreference, resolveLayoutMode } from './layoutMode';
import type { LayoutPreference } from './layoutMode';
import {
  DEFAULT_WEIGHTS_CACHE_KEY,
  DEMO_VIDEO_URL,
  getAppBaseUrl,
  getDefaultWeightUrls,
  TARGET_MODEL_PRESETS,
} from './presets';
import { ArOverlayRenderer } from './renderer';
import { buildTemplateBank, serializeTemplateBankBinary } from './templateBank';
import { runAutotest } from './testHarness';
import { UNIT_SCALE_FACTORS } from './types';
import type { CameraIntrinsics, TrackingState, UnitScale, WorkerInitProgress } from './types';
import { formatEngineShortName } from './weightUtils';
import { PoseWorkerClient } from './workerClient';

const LAYOUT_STORAGE_KEY = 'mobile-cad-pose:layout-pref';

const stage = document.getElementById('stage') as HTMLElement;
const video = document.getElementById('camera-video') as HTMLVideoElement;
const arCanvas = document.getElementById('ar-canvas') as HTMLCanvasElement;
const fxCanvas = document.getElementById('fx-canvas') as HTMLCanvasElement;
const fxCtx = fxCanvas.getContext('2d');
const hudRoot = document.getElementById('hud-root') as HTMLElement;

const worker = new PoseWorkerClient();
const arRenderer = new ArOverlayRenderer(arCanvas);
const fxDpr = arRenderer.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2);

let currentUnitChoice: UnitScaleChoice = 'auto';
let currentTargetLongestDimM: number | null = 0.16;
let currentPresetId: string | null = 'dualsense';
let currentPresetLabel = 'PS5 DualSense';
let currentPrebuiltTemplateUrl: string | undefined = TARGET_MODEL_PRESETS[0]?.prebuiltTemplateUrl;
let currentCadRaw: THREE.Object3D | null = null;
let currentModelHash: string | null = null;
let intrinsicsOverride: Partial<CameraIntrinsics> | null = null;
let templateCount = 0;
let enginePrecision = '--';
let usingMock = false;
let engineReady = false;
let engineInitializing = false;
let currentState: TrackingState = 'INIT';
let lastVitMs = 0;
let lastTrackMs = 0;
let lastInliers = 0;
let lastInlierRatio = 0;
let lastPoints2d: number[] = [];
let lastCaptureW = 640;
let lastCaptureH = 480;
let lastPoseR: number[] = [1, 0, 0, 0, 1, 0, 0, 0, 1];
let lastPoseT: number[] = [0, 0, -0.5];
let refPoseR: number[] | null = null;
let poseVisible = false;
let needsReloc = true;
let showFeaturePoints = true;
let activeStream: MediaStream | null = null;
let uploadedVideoUrl: string | null = null;
let currentSource: InputSource = 'demo';
let syncPausedForReloc = false;
let stageCssW = 640;
let stageCssH = 480;
let fxCleared = false;

const eulerScratch: EulerDegrees = { pitchDeg: 0, yawDeg: 0, rollDeg: 0 };

const captureCanvas = document.createElement('canvas');
const captureCtx = captureCanvas.getContext('2d', { willReadFrequently: true });

function loadInitialLayoutPreference(): LayoutPreference {
  const params = new URLSearchParams(window.location.search);
  const fromQuery = parseLayoutPreference(params.get('mode'));
  if (fromQuery) return fromQuery;
  try {
    const saved = parseLayoutPreference(window.localStorage.getItem(LAYOUT_STORAGE_KEY));
    if (saved) return saved;
  } catch {
    // localStorage may be unavailable in restricted contexts
  }
  return 'auto';
}

let layoutPreference: LayoutPreference = loadInitialLayoutPreference();

function applyLayoutMode(): void {
  const effective = resolveLayoutMode(layoutPreference, window.innerWidth, window.innerHeight);
  hud.setLayoutState(layoutPreference, effective);
}

function setLayoutPreference(pref: LayoutPreference): void {
  layoutPreference = pref;
  try {
    window.localStorage.setItem(LAYOUT_STORAGE_KEY, pref);
  } catch {
    // ignore storage quota/privacy errors
  }
  applyLayoutMode();
  handleResize();
}

function computeIntrinsics(width: number, height: number): CameraIntrinsics {
  const defaultF = 0.8 * Math.max(width, height);
  return {
    fx: intrinsicsOverride?.fx ?? defaultF,
    fy: intrinsicsOverride?.fy ?? defaultF,
    cx: intrinsicsOverride?.cx ?? width / 2,
    cy: intrinsicsOverride?.cy ?? height / 2,
    width,
    height,
  };
}

/**
 * Center the CAD model around its bounding-box center ONCE so that
 * `buildTemplateBank()` and `arRenderer.setCadObject()` share the exact same origin.
 */
function prepareCadModel(
  raw: THREE.Object3D,
  unitChoice: UnitScaleChoice,
  targetLongestDimM: number | null,
): { group: THREE.Group; effectiveScale: UnitScale; size: THREE.Vector3 } {
  const cloned = raw.clone(true);
  cloned.updateMatrixWorld(true);

  const rawBox = new THREE.Box3().setFromObject(cloned);
  const rawSize = new THREE.Vector3();
  rawBox.getSize(rawSize);
  const maxRaw = Math.max(rawSize.x, rawSize.y, rawSize.z, 1e-6);

  let scaleFactor = 1.0;
  let effectiveScale: UnitScale = 'm';
  if (unitChoice === 'auto') {
    if (targetLongestDimM && targetLongestDimM > 0) {
      scaleFactor = targetLongestDimM / maxRaw;
    } else if (maxRaw > 50) {
      scaleFactor = 0.001;
      effectiveScale = 'mm';
    } else if (maxRaw > 2) {
      scaleFactor = 0.01;
      effectiveScale = 'cm';
    }
  } else {
    scaleFactor = UNIT_SCALE_FACTORS[unitChoice];
    effectiveScale = unitChoice;
  }

  cloned.scale.multiplyScalar(scaleFactor);
  cloned.updateMatrixWorld(true);

  const scaledBox = new THREE.Box3().setFromObject(cloned);
  const center = new THREE.Vector3();
  scaledBox.getCenter(center);

  const group = new THREE.Group();
  cloned.position.sub(center);
  group.add(cloned);
  group.updateMatrixWorld(true);

  const finalBox = new THREE.Box3().setFromObject(group);
  const size = new THREE.Vector3();
  finalBox.getSize(size);
  return { group, effectiveScale, size };
}

let rebuildInFlight: Promise<void> | null = null;
let rebuildQueued = false;

async function rebuildCurrentCadTemplates(): Promise<void> {
  if (!currentCadRaw || !currentModelHash) return;
  if (rebuildInFlight) {
    rebuildQueued = true;
    await rebuildInFlight;
    return;
  }

  const runOnce = async () => {
    if (!currentCadRaw || !currentModelHash) return;
    const { group, effectiveScale, size } = prepareCadModel(
      currentCadRaw,
      currentUnitChoice,
      currentTargetLongestDimM,
    );

    hud.setBbox(size.x, size.y, size.z);
    arRenderer.setCadObject(group);

    // Defer worker template upload until engine weights finish initializing
    if (!engineReady) {
      return;
    }

    hud.setStatus('載入 42 視角特徵模板...');
    const { views, source } = await buildTemplateBank(
      group,
      currentModelHash,
      effectiveScale,
      worker,
      (done, total) => {
        hud.setStatus(`模板特徵 ${done}/${total}`);
      },
      usingMock,
      enginePrecision,
      currentPrebuiltTemplateUrl,
    );
    templateCount = views.length;
    needsReloc = true;
    const engineName = formatEngineShortName(enginePrecision);
    hud.setStatus(
      source === 'prebuilt'
        ? `${engineName} · 模板就緒 (預建)`
        : source === 'indexeddb'
          ? `${engineName} · 模板就緒 (快取)`
          : `${engineName} · 模板就緒`,
    );
  };

  rebuildInFlight = (async () => {
    try {
      do {
        rebuildQueued = false;
        await runOnce();
      } while (rebuildQueued);
    } finally {
      rebuildInFlight = null;
    }
  })();

  await rebuildInFlight;
}

async function loadGlbFromBuffer(buffer: ArrayBuffer, targetLongestDimM: number | null): Promise<void> {
  currentModelHash = await sha256Hex(buffer);
  currentTargetLongestDimM = targetLongestDimM;
  const loader = new GLTFLoader();
  const gltf = await loader.parseAsync(buffer, '');
  currentCadRaw = gltf.scene;
  await rebuildCurrentCadTemplates();
}

async function loadPresetModel(presetId: string): Promise<void> {
  const preset = TARGET_MODEL_PRESETS.find((p) => p.id === presetId);
  if (!preset) return;
  try {
    currentPresetId = preset.id;
    currentPresetLabel = preset.label;
    currentPrebuiltTemplateUrl = preset.prebuiltTemplateUrl;
    hud.setActiveModelLabel(preset.label);
    if (engineReady) {
      hud.setStatus(`載入模型 ${preset.label}...`);
    }
    const resp = await fetch(preset.url);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} for ${preset.url}`);
    }
    const buffer = await resp.arrayBuffer();
    await loadGlbFromBuffer(buffer, preset.targetLongestDimM);
  } catch (err) {
    hud.setStatus('預設模型載入失敗');
    console.error('Preset load error:', err);
  }
}

async function initializeEngine(forceRefresh = false): Promise<void> {
  if (engineInitializing) return;
  engineInitializing = true;
  engineReady = false;
  templateCount = 0;
  poseVisible = false;
  currentState = 'INIT';
  hud.hideNotice();
  hud.setWeightCacheInfo('loading');
  hud.setStatus(forceRefresh ? '重新下載模型權重...' : '載入模型權重中...');

  const onProgress = (progress: WorkerInitProgress) => {
    hud.setLoadingProgress(progress);
    if (progress.phase === 'download' && progress.totalBytes) {
      const pct = Math.min(100, Math.round(((progress.loadedBytes ?? 0) / progress.totalBytes) * 100));
      hud.setStatus(`下載權重 ${pct}%...`);
    } else if (progress.phase === 'init') {
      hud.setStatus('初始化推論引擎...');
    }
  };

  try {
    const modelUrls = getDefaultWeightUrls();
    const initRes = await worker.call(
      'init',
      {
        modelUrls,
        appBaseUrl: getAppBaseUrl(),
        preferF16: true,
        cacheKey: DEFAULT_WEIGHTS_CACHE_KEY,
        forceRefresh,
      },
      undefined,
      onProgress,
    );

    enginePrecision = initRes.precision;
    usingMock = initRes.usingMock;
    engineReady = true;

    hud.setWeightCacheInfo(
      initRes.weightSource ?? 'none',
      initRes.weightBytes,
      initRes.backendInfo,
    );

    if (usingMock) {
      hud.hideLoadingProgress();
      if (initRes.initError) {
        console.warn('[engine] falling back to preview sim:', initRes.initError);
      }
      hud.showMockWarning(initRes.initError);
      hud.setStatus('預覽模擬模式就緒');
    } else {
      window.setTimeout(() => hud.hideLoadingProgress(), 350);
      if (initRes.backendInfo) {
        console.info('[engine] backend:', initRes.backendInfo);
      }
      if (enginePrecision === 'wasm-simd-f32') {
        hud.showCpuBackendNotice(initRes.backendInfo, initRes.weightSource);
      } else {
        hud.hideNotice();
      }
      const cacheSuffix = initRes.weightSource === 'indexeddb' ? ' (快取)' : '';
      hud.setStatus(`${formatEngineShortName(enginePrecision)} 就緒${cacheSuffix}`);
    }

    if (currentCadRaw && currentModelHash) {
      await rebuildCurrentCadTemplates();
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    enginePrecision = 'mock';
    usingMock = true;
    engineReady = true;
    hud.hideLoadingProgress();
    hud.setWeightCacheInfo('none');
    hud.showMockWarning(msg);
    hud.setStatus('預覽模擬模式就緒');
    if (currentCadRaw && currentModelHash) {
      await rebuildCurrentCadTemplates();
    }
  } finally {
    engineInitializing = false;
  }
}

function arrayBufferToBase64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  const chunkSize = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const chunk = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    binary += String.fromCharCode(...chunk);
  }
  return btoa(binary);
}

window.__EXPORT_PRESET_TEMPLATES__ = async (): Promise<Record<string, string>> => {
  const out: Record<string, string> = {};
  const loader = new GLTFLoader();
  for (const preset of TARGET_MODEL_PRESETS) {
    const resp = await fetch(preset.url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${preset.url}`);
    const buffer = await resp.arrayBuffer();
    const modelHash = await sha256Hex(buffer);
    const gltf = await loader.parseAsync(buffer, '');
    const { group, effectiveScale } = prepareCadModel(
      gltf.scene,
      preset.unitScale,
      preset.targetLongestDimM,
    );
    const { views } = await buildTemplateBank(
      group,
      `${modelHash}_export`,
      effectiveScale,
      worker,
      undefined,
      false,
      enginePrecision,
      undefined,
    );
    const bin = serializeTemplateBankBinary(views);
    out[preset.id] = arrayBufferToBase64(bin);
  }
  return out;
};

function stopCamera(): void {
  if (activeStream) {
    activeStream.getTracks().forEach((t) => t.stop());
    activeStream = null;
  }
  video.srcObject = null;
}

async function startCamera(): Promise<boolean> {
  stopCamera();
  video.removeAttribute('src');
  video.loop = false;
  if (!navigator.mediaDevices?.getUserMedia) {
    hud.setStatus('瀏覽器不支援相機 API');
    return false;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    });
    activeStream = stream;
    video.srcObject = stream;
    await video.play();
    handleResize();
    return true;
  } catch (err) {
    console.warn('Camera permission/init failed:', err);
    hud.setStatus('無法存取相機');
    return false;
  }
}

async function loadVideoSource(url: string, label: string): Promise<void> {
  stopCamera();
  video.src = url;
  video.loop = true;
  video.muted = true;
  video.playsInline = true;
  try {
    await video.play();
    handleResize();
    needsReloc = true;
    if (engineReady) {
      hud.setStatus(label);
    }
  } catch (err) {
    console.warn('Video play failed:', err);
    if (engineReady) {
      hud.setStatus('點擊播放以開始影片');
    }
  }
}

const hud = new PoseHud(hudRoot, {
  onInputSourceChange: async (source) => {
    currentSource = source;
    if (source === 'demo') {
      hud.setSelectedPreset('dualsense');
      await loadVideoSource(DEMO_VIDEO_URL, '示範影片播放中');
      await loadPresetModel('dualsense');
    } else if (source === 'camera') {
      await startCamera();
    } else if (source === 'upload_video' && uploadedVideoUrl) {
      await loadVideoSource(uploadedVideoUrl, '已載入自訂影片');
    }
  },
  onVideoUpload: async (file) => {
    if (uploadedVideoUrl) URL.revokeObjectURL(uploadedVideoUrl);
    uploadedVideoUrl = URL.createObjectURL(file);
    currentSource = 'upload_video';
    hud.setActiveSource('upload_video');
    await loadVideoSource(uploadedVideoUrl, `影片: ${file.name}`);
  },
  onPresetSelect: async (presetId) => {
    await loadPresetModel(presetId);
  },
  onGlbUpload: async (file) => {
    try {
      currentPresetId = null;
      currentPresetLabel = file.name.replace(/\.(glb|gltf)$/i, '');
      currentPrebuiltTemplateUrl = undefined;
      hud.setActiveModelLabel(currentPresetLabel);
      hud.setStatus('載入自訂 3D 模型...');
      const buffer = await file.arrayBuffer();
      await loadGlbFromBuffer(buffer, null);
    } catch (err) {
      hud.setStatus('GLB 載入失敗');
      console.error('GLB load error:', err);
    }
  },
  onUnitScaleChange: async (scale) => {
    currentUnitChoice = scale;
    await rebuildCurrentCadTemplates();
  },
  onIntrinsicsOverride: (override) => {
    intrinsicsOverride = override;
    handleResize();
  },
  onZeroPose: () => {
    refPoseR = [...lastPoseR];
  },
  onResetZeroPose: () => {
    refPoseR = null;
  },
  onTogglePlay: () => {
    if (video.paused) {
      video.play().catch(() => {});
    } else {
      video.pause();
    }
  },
  onSeek: (timeSec) => {
    if (Number.isFinite(timeSec)) {
      video.currentTime = timeSec;
      needsReloc = true;
    }
  },
  onPlaybackRateChange: (rate) => {
    video.playbackRate = rate;
  },
  onForceRelocalize: () => {
    needsReloc = true;
  },
  onLayoutPreferenceChange: (pref) => {
    setLayoutPreference(pref);
  },
  onOverlayToggleChange: (next) => {
    if (typeof next.points === 'boolean') {
      showFeaturePoints = next.points;
    }
    arRenderer.setOverlayVisibility({
      ...(typeof next.hologram === 'boolean' ? { hologram: next.hologram } : {}),
      ...(typeof next.edges === 'boolean' ? { edges: next.edges } : {}),
      ...(typeof next.brackets === 'boolean' ? { brackets: next.brackets } : {}),
      ...(typeof next.axes === 'boolean' ? { axes: next.axes } : {}),
    });
  },
  onRetryWeights: (forceRefresh) => {
    void initializeEngine(forceRefresh);
  },
});

function handleResize(): void {
  applyLayoutMode();

  const winW = window.innerWidth;
  const winH = window.innerHeight;
  const vw = video.videoWidth || 640;
  const vh = video.videoHeight || 480;
  const aspect = vw / vh;

  let stageW = winW;
  let stageH = winW / aspect;
  if (stageH > winH) {
    stageH = winH;
    stageW = winH * aspect;
  }
  stageCssW = Math.max(1, Math.round(stageW));
  stageCssH = Math.max(1, Math.round(stageH));
  stage.style.width = `${stageCssW}px`;
  stage.style.height = `${stageCssH}px`;

  arRenderer.resize(stageCssW, stageCssH);
  fxCanvas.width = Math.round(stageCssW * fxDpr);
  fxCanvas.height = Math.round(stageCssH * fxDpr);
  if (fxCtx) {
    fxCtx.setTransform(fxDpr, 0, 0, fxDpr, 0, 0);
  }
  fxCleared = false;

  hud.setRoiSize(Math.min(stageCssW, stageCssH) * 0.84);
  const intr = computeIntrinsics(vw, vh);
  arRenderer.setIntrinsics(intr);
  hud.setDefaultIntrinsics(intr);
}

function drawFxOverlay(pitchDeg: number, yawDeg: number, rollDeg: number): void {
  if (!fxCtx) return;
  const w = stageCssW;
  const h = stageCssH;

  if (currentState !== 'TRACKING' || !poseVisible) {
    if (!fxCleared) {
      fxCtx.clearRect(0, 0, w, h);
      fxCleared = true;
    }
    return;
  }

  fxCleared = false;
  fxCtx.clearRect(0, 0, w, h);

  // Draw crisp 2D feature points without expensive per-arc shadowBlur
  if (showFeaturePoints && lastPoints2d.length >= 2) {
    const sx = w / Math.max(1, lastCaptureW);
    const sy = h / Math.max(1, lastCaptureH);

    fxCtx.fillStyle = 'rgba(16, 255, 152, 0.28)';
    fxCtx.beginPath();
    for (let i = 0; i + 1 < lastPoints2d.length; i += 2) {
      const px = lastPoints2d[i] * sx;
      const py = lastPoints2d[i + 1] * sy;
      fxCtx.moveTo(px + 5.5, py);
      fxCtx.arc(px, py, 5.5, 0, Math.PI * 2);
    }
    fxCtx.fill();

    fxCtx.fillStyle = '#10ff98';
    fxCtx.beginPath();
    for (let i = 0; i + 1 < lastPoints2d.length; i += 2) {
      const px = lastPoints2d[i] * sx;
      const py = lastPoints2d[i + 1] * sy;
      fxCtx.moveTo(px + 2.4, py);
      fxCtx.arc(px, py, 2.4, 0, Math.PI * 2);
    }
    fxCtx.fill();
  }

  // Draw floating LOCKED label near projected CAD center
  const center = arRenderer.getProjectedCenter(w, h);
  if (center.visible) {
    const name = currentPresetId ? currentPresetLabel.split(' ')[0] : currentPresetLabel;
    const text = `LOCKED · ${name} · P:${pitchDeg.toFixed(0)}° Y:${yawDeg.toFixed(0)}° R:${rollDeg.toFixed(0)}°`;
    fxCtx.font = '600 11px "JetBrains Mono", ui-monospace, SFMono-Regular, monospace';
    const tw = fxCtx.measureText(text).width;
    const padX = 8;
    const boxW = tw + padX * 2;
    const boxH = 22;
    const bx = Math.max(8, Math.min(w - boxW - 8, center.x - boxW / 2));
    const by = Math.max(8, Math.min(h - boxH - 8, center.y - Math.min(48, h * 0.22)));

    fxCtx.fillStyle = 'rgba(5, 20, 18, 0.86)';
    fxCtx.strokeStyle = 'rgba(16, 255, 152, 0.85)';
    fxCtx.lineWidth = 1.25;
    fxCtx.beginPath();
    fxCtx.roundRect(bx, by, boxW, boxH, 6);
    fxCtx.fill();
    fxCtx.stroke();

    fxCtx.fillStyle = '#10ff98';
    fxCtx.textBaseline = 'middle';
    fxCtx.fillText(text, bx + padX, by + boxH / 2 + 0.5);
  }
}

window.addEventListener('keydown', (event) => {
  const tag = (event.target as HTMLElement | null)?.tagName;
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
  if (event.key === 'h' || event.key === 'H') {
    hud.toggleHudCollapsed();
  } else if (event.key === 'r' || event.key === 'R') {
    needsReloc = true;
  } else if (event.key === '0') {
    refPoseR = [...lastPoseR];
  } else if (event.key === ' ' && currentSource !== 'camera') {
    event.preventDefault();
    if (video.paused) {
      video.play().catch(() => {});
    } else {
      video.pause();
    }
  }
});

async function bootstrap(): Promise<void> {
  video.addEventListener('loadedmetadata', handleResize);
  window.addEventListener('resize', handleResize);
  handleResize();

  const params = new URLSearchParams(window.location.search);
  if (params.get('autotest') === '1') {
    await initializeEngine(false);
    await runAutotest(worker, arRenderer, hud, enginePrecision, usingMock);
    return;
  }

  // Non-blocking startup: begin demo video, default CAD mesh, and real WASM/weights load in parallel
  // so users immediately see smooth video playback with a live download/init progress bar.
  hud.setActiveSource('demo');
  hud.setSelectedPreset('dualsense');

  const enginePromise = initializeEngine(false);
  const mediaPromise = Promise.all([
    loadVideoSource(DEMO_VIDEO_URL, '示範影片播放中'),
    loadPresetModel('dualsense'),
  ]);

  let lastFrameTime = performance.now();
  let lastRelocTime = 0;
  let busyReloc = false;
  let busyTrack = false;

  const scheduleNextFrame = () => {
    if (arRenderer.isSoftwareGl) {
      arRenderer.scheduleAfterDraw(() => loop(performance.now()));
    } else {
      requestAnimationFrame(loop);
    }
  };

  const loop = (now: number) => {
    const dtSec = Math.max(0.001, (now - lastFrameTime) / 1000);
    lastFrameTime = now;

    if (currentSource !== 'camera') {
      hud.updateVideoState(video.currentTime, video.duration, video.paused);
    }

    const canSampleFrame =
      engineReady &&
      video.readyState >= 2 &&
      captureCtx &&
      templateCount > 0 &&
      (currentSource === 'camera' || !video.paused || needsReloc);

    if (canSampleFrame) {
      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;
      const scale = vw > 640 ? 640 / vw : 1;
      const cw = Math.max(1, Math.round(vw * scale));
      const ch = Math.max(1, Math.round(vh * scale));
      const intr = computeIntrinsics(cw, ch);
      arRenderer.setIntrinsics(intr);

      const shouldReloc = !busyReloc && (needsReloc || now - lastRelocTime > 4000);
      const shouldTrack = !shouldReloc && !busyTrack && currentState === 'TRACKING';

      if (shouldReloc || shouldTrack) {
        if (captureCanvas.width !== cw || captureCanvas.height !== ch) {
          captureCanvas.width = cw;
          captureCanvas.height = ch;
        }
        captureCtx.drawImage(video, 0, 0, cw, ch);
        const imageData = captureCtx.getImageData(0, 0, cw, ch);
        const rgba = new Uint8Array(imageData.data.buffer);

        if (shouldReloc) {
          busyReloc = true;
          lastRelocTime = now;
          lastCaptureW = cw;
          lastCaptureH = ch;
          const wasTracking = currentState === 'TRACKING' && !needsReloc;
          if (!usingMock && currentSource !== 'camera' && needsReloc && !video.paused) {
            video.pause();
            syncPausedForReloc = true;
          }
          const roiSize = Math.min(cw, ch, Math.round(Math.min(cw, ch) * 0.84));
          const roiX = Math.floor((cw - roiSize) / 2);
          const roiY = Math.floor((ch - roiSize) / 2);
          worker
            .call(
              'relocalize_from_buffer',
              {
                rgba,
                width: cw,
                height: ch,
                roiX,
                roiY,
                roiSize,
                fx: intr.fx,
                fy: intr.fy,
                cx: intr.cx,
                cy: intr.cy,
              },
              [rgba.buffer],
            )
            .then((res) => {
              lastVitMs = res.vit_ms;
              if (wasTracking && !(res.state === 'TRACKING' && res.inliers >= 10)) {
                return;
              }
              const prevState = currentState;
              currentState = res.state;
              lastInliers = res.inliers;
              lastInlierRatio =
                res.total_matches > 0 ? res.inliers / res.total_matches : 0;
              lastPoseR = res.r_gl;
              lastPoseT = res.t_gl;
              lastPoints2d = res.points_2d ?? [];
              poseVisible = res.state === 'TRACKING';
              needsReloc = res.state !== 'TRACKING';
              if (res.state === 'TRACKING' && prevState !== 'TRACKING') {
                arRenderer.triggerLockOn(performance.now());
              }
              if (syncPausedForReloc) {
                syncPausedForReloc = false;
                video.play().catch(() => {});
              }
            })
            .catch((err) => {
              console.error('Reloc error:', err);
              if (syncPausedForReloc) {
                syncPausedForReloc = false;
                video.play().catch(() => {});
              }
            })
            .finally(() => {
              busyReloc = false;
            });
        } else {
          busyTrack = true;
          lastCaptureW = cw;
          lastCaptureH = ch;
          worker
            .call(
              'track_frame_from_buffer',
              {
                rgba,
                width: cw,
                height: ch,
                dtSec,
                fx: intr.fx,
                fy: intr.fy,
                cx: intr.cx,
                cy: intr.cy,
              },
              [rgba.buffer],
            )
            .then((res) => {
              currentState = res.state;
              lastTrackMs = res.track_ms;
              lastInliers = res.inliers;
              lastInlierRatio = res.inlier_ratio;
              lastPoseR = res.r_gl;
              lastPoseT = res.t_gl;
              lastPoints2d = res.points_2d ?? [];
              poseVisible = res.state === 'TRACKING';
              if (res.needs_reloc) needsReloc = true;
            })
            .catch((err) => console.error('Track error:', err))
            .finally(() => {
              busyTrack = false;
            });
        }
      }
    }

    arRenderer.updatePose(lastPoseR, lastPoseT, poseVisible);
    arRenderer.render(now);

    const euler = extractEulerDegrees(lastPoseR, refPoseR, eulerScratch);
    drawFxOverlay(euler.pitchDeg, euler.yawDeg, euler.rollDeg);
    hud.updatePoseAngles(euler.pitchDeg, euler.yawDeg, euler.rollDeg, lastPoseT);

    hud.updateMetrics({
      state: currentState,
      vitMs: lastVitMs,
      trackMs: lastTrackMs,
      inliers: lastInliers,
      inlierRatio: lastInlierRatio,
      precision: enginePrecision,
      templateCount,
      loading: engineInitializing,
    });

    scheduleNextFrame();
  };

  scheduleNextFrame();
  await Promise.allSettled([enginePromise, mediaPromise]);
}

bootstrap();
