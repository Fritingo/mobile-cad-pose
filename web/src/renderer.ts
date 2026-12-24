import * as THREE from 'three';
import { makePinholeProjectionMatrix, poseToMatrix4 } from './coords';
import type { CameraIntrinsics } from './types';

export interface OverlayVisibility {
  hologram: boolean;
  edges: boolean;
  brackets: boolean;
  axes: boolean;
}

const _projScratch = new THREE.Matrix4();
const _worldPosScratch = new THREE.Vector3();

function detectSoftwareWebGL(): boolean {
  try {
    const probeCanvas = document.createElement('canvas');
    const gl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) || '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render|Mesa/i.test(gpu);
  } catch {
    return true;
  }
}

function createHologramMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uLockFlash: { value: 0 },
      uColorBase: { value: new THREE.Color(0x0ea5e9) },
      uColorRim: { value: new THREE.Color(0x22f3ff) },
      uColorFlash: { value: new THREE.Color(0x10ff98) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying vec3 vLocalPos;
      void main() {
        vLocalPos = position;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mvPos.xyz;
        vNormalView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uLockFlash;
      uniform vec3 uColorBase;
      uniform vec3 uColorRim;
      uniform vec3 uColorFlash;
      varying vec3 vNormalView;
      varying vec3 vViewPos;
      varying vec3 vLocalPos;
      void main() {
        vec3 N = normalize(vNormalView);
        vec3 V = normalize(vViewPos);
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.4);
        float scan = 0.5 + 0.5 * sin(vLocalPos.y * 140.0 - uTime * 7.5);
        float sweep = smoothstep(0.92, 1.0, scan);
        vec3 col = mix(uColorBase, uColorRim, fresnel * 0.85 + sweep * 0.55);
        col = mix(col, uColorFlash, uLockFlash * 0.75);
        float alpha = clamp(0.14 + fresnel * 0.42 + sweep * 0.22 + uLockFlash * 0.28, 0.0, 0.92);
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
  });
}

function createObbCornerBrackets(bbox: THREE.Box3, color = 0x10ff98): THREE.LineSegments {
  const min = bbox.min;
  const max = bbox.max;
  const size = new THREE.Vector3();
  bbox.getSize(size);
  const arm = Math.max(Math.min(size.x, size.y, size.z) * 0.24, 0.008);

  const verts: number[] = [];
  const corners = [
    [min.x, min.y, min.z, 1, 1, 1],
    [max.x, min.y, min.z, -1, 1, 1],
    [min.x, max.y, min.z, 1, -1, 1],
    [max.x, max.y, min.z, -1, -1, 1],
    [min.x, min.y, max.z, 1, 1, -1],
    [max.x, min.y, max.z, -1, 1, -1],
    [min.x, max.y, max.z, 1, -1, -1],
    [max.x, max.y, max.z, -1, -1, -1],
  ];
  for (const [cx, cy, cz, sx, sy, sz] of corners) {
    verts.push(cx, cy, cz, cx + sx * arm, cy, cz);
    verts.push(cx, cy, cz, cx, cy + sy * arm, cz);
    verts.push(cx, cy, cz, cx, cy, cz + sz * arm);
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  const mat = new THREE.LineBasicMaterial({
    color,
    transparent: true,
    opacity: 0.96,
    depthTest: false,
  });
  const lines = new THREE.LineSegments(geom, mat);
  lines.renderOrder = 12;
  return lines;
}

export class ArOverlayRenderer {
  private canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private cadGroup: THREE.Group;
  private holoMat: THREE.ShaderMaterial;
  private edgeMat: THREE.LineBasicMaterial;
  private axesHelper: THREE.AxesHelper;
  private holoMeshRoot: THREE.Object3D | null = null;
  private edgeGroup: THREE.Group | null = null;
  private obbBrackets: THREE.LineSegments | null = null;
  private shockwaveRing: THREE.Mesh | null = null;
  private shockwaveRadius = 0.1;
  private lockTimestampMs = -10000;
  private startTimeMs = performance.now();
  private contextLost = false;
  private disposed = false;
  private lastIntrinsicsKey = '';
  private overlayVis: OverlayVisibility = {
    hologram: true,
    edges: true,
    brackets: true,
    axes: true,
  };
  private disposableGeometries: THREE.BufferGeometry[] = [];
  private disposableMaterials: THREE.Material[] = [];

  public readonly isSoftwareGl: boolean;

  private readonly onContextLost = (event: Event) => {
    event.preventDefault();
    this.contextLost = true;
  };

  private readonly onContextRestored = () => {
    this.contextLost = false;
  };

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.isSoftwareGl = detectSoftwareWebGL();
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      alpha: true,
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setPixelRatio(
      this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2),
    );
    this.renderer.setClearColor(0x000000, 0);

    canvas.addEventListener('webglcontextlost', this.onContextLost, false);
    canvas.addEventListener('webglcontextrestored', this.onContextRestored, false);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.01, 100);
    this.camera.matrixAutoUpdate = true;

    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x0f172a, 0.85);
    const dir = new THREE.DirectionalLight(0xfffbeb, 1.1);
    dir.position.set(1, 2, 2);
    this.scene.add(hemi, dir);

    this.cadGroup = new THREE.Group();
    this.cadGroup.matrixAutoUpdate = false;
    this.cadGroup.visible = false;
    this.scene.add(this.cadGroup);

    this.holoMat = createHologramMaterial();
    this.edgeMat = new THREE.LineBasicMaterial({
      color: 0x22f3ff,
      transparent: true,
      opacity: 0.92,
      depthTest: false,
    });

    this.axesHelper = new THREE.AxesHelper(0.1);
    this.cadGroup.add(this.axesHelper);
  }

  resize(width: number, height: number): void {
    if (width <= 0 || height <= 0) return;
    this.renderer.setSize(width, height, false);
  }

  setIntrinsics(intrinsics: CameraIntrinsics): void {
    const key = `${intrinsics.fx.toFixed(2)}|${intrinsics.fy.toFixed(2)}|${intrinsics.cx.toFixed(2)}|${intrinsics.cy.toFixed(2)}|${intrinsics.width}|${intrinsics.height}`;
    if (key === this.lastIntrinsicsKey) return;
    this.lastIntrinsicsKey = key;

    makePinholeProjectionMatrix(
      intrinsics.fx,
      intrinsics.fy,
      intrinsics.cx,
      intrinsics.cy,
      intrinsics.width,
      intrinsics.height,
      0.01,
      100.0,
      _projScratch,
    );
    this.camera.projectionMatrix.copy(_projScratch);
    this.camera.projectionMatrixInverse.copy(_projScratch).invert();
  }

  setOverlayVisibility(partial: Partial<OverlayVisibility>): void {
    this.overlayVis = { ...this.overlayVis, ...partial };
    if (this.holoMeshRoot) this.holoMeshRoot.visible = this.overlayVis.hologram;
    if (this.edgeGroup) this.edgeGroup.visible = this.overlayVis.edges;
    if (this.obbBrackets) this.obbBrackets.visible = this.overlayVis.brackets;
    this.axesHelper.visible = this.overlayVis.axes;
  }

  getOverlayVisibility(): OverlayVisibility {
    return { ...this.overlayVis };
  }

  triggerLockOn(nowMs = performance.now()): void {
    this.lockTimestampMs = nowMs;
  }

  private clearPreviousCadResources(): void {
    const toRemove: THREE.Object3D[] = [];
    for (const child of this.cadGroup.children) {
      if (child !== this.axesHelper) toRemove.push(child);
    }
    for (const child of toRemove) {
      this.cadGroup.remove(child);
    }
    for (const geom of this.disposableGeometries) {
      geom.dispose();
    }
    this.disposableGeometries = [];
    for (const mat of this.disposableMaterials) {
      mat.dispose();
    }
    this.disposableMaterials = [];
    this.holoMeshRoot = null;
    this.edgeGroup = null;
    this.obbBrackets = null;
    this.shockwaveRing = null;
  }

  setCadObject(object: THREE.Object3D): void {
    this.clearPreviousCadResources();

    const clone = object.clone(true);
    const edgeGroup = new THREE.Group();
    clone.traverse((node) => {
      if ((node as THREE.Mesh).isMesh) {
        const mesh = node as THREE.Mesh;
        mesh.material = this.holoMat;
        if (mesh.geometry) {
          const edges = new THREE.EdgesGeometry(mesh.geometry, 28);
          this.disposableGeometries.push(edges);
          const lines = new THREE.LineSegments(edges, this.edgeMat);
          lines.matrixAutoUpdate = false;
          mesh.updateWorldMatrix(true, false);
          lines.matrix.copy(mesh.matrixWorld);
          lines.renderOrder = 8;
          edgeGroup.add(lines);
        }
      }
    });
    clone.visible = this.overlayVis.hologram;
    edgeGroup.visible = this.overlayVis.edges;
    this.holoMeshRoot = clone;
    this.edgeGroup = edgeGroup;
    this.cadGroup.add(clone);
    this.cadGroup.add(edgeGroup);

    const bbox = new THREE.Box3().setFromObject(object);
    const size = new THREE.Vector3();
    bbox.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z, 0.05);

    const brackets = createObbCornerBrackets(bbox, 0x10ff98);
    brackets.visible = this.overlayVis.brackets;
    this.disposableGeometries.push(brackets.geometry);
    this.disposableMaterials.push(brackets.material as THREE.Material);
    this.obbBrackets = brackets;
    this.cadGroup.add(brackets);

    // Expanding shockwave pulse ring on lock acquisition
    this.shockwaveRadius = maxDim * 0.55;
    const ringGeom = new THREE.RingGeometry(this.shockwaveRadius * 0.88, this.shockwaveRadius, 48);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x10ff98,
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthTest: false,
      depthWrite: false,
    });
    this.disposableGeometries.push(ringGeom);
    this.disposableMaterials.push(ringMat);
    this.shockwaveRing = new THREE.Mesh(ringGeom, ringMat);
    this.shockwaveRing.renderOrder = 14;
    this.cadGroup.add(this.shockwaveRing);

    this.axesHelper.scale.setScalar(maxDim * 7.5);
    this.axesHelper.renderOrder = 10;
    this.axesHelper.visible = this.overlayVis.axes;
  }

  updatePose(rGl: readonly number[], tGl: readonly number[], visible: boolean): void {
    this.cadGroup.visible = visible;
    if (visible) {
      poseToMatrix4(rGl, tGl, this.cadGroup.matrix);
      this.cadGroup.matrixWorldNeedsUpdate = true;
    }
  }

  getProjectedCenter(width: number, height: number): { x: number; y: number; visible: boolean } {
    if (!this.cadGroup.visible) return { x: 0, y: 0, visible: false };
    _worldPosScratch.setFromMatrixPosition(this.cadGroup.matrix);
    _worldPosScratch.project(this.camera);
    if (_worldPosScratch.z < -1 || _worldPosScratch.z > 1) return { x: 0, y: 0, visible: false };
    return {
      x: (_worldPosScratch.x * 0.5 + 0.5) * width,
      y: (-_worldPosScratch.y * 0.5 + 0.5) * height,
      visible: true,
    };
  }

  render(nowMs = performance.now()): void {
    if (this.disposed || this.contextLost) return;
    const elapsedSec = (nowMs - this.startTimeMs) / 1000;
    const sinceLockMs = nowMs - this.lockTimestampMs;
    const flash = sinceLockMs >= 0 && sinceLockMs < 450 ? 1.0 - sinceLockMs / 450 : 0.0;

    this.holoMat.uniforms.uTime.value = elapsedSec;
    this.holoMat.uniforms.uLockFlash.value = flash;

    if (this.shockwaveRing) {
      const mat = this.shockwaveRing.material as THREE.MeshBasicMaterial;
      if (sinceLockMs >= 0 && sinceLockMs < 550 && this.cadGroup.visible) {
        const t = sinceLockMs / 550;
        const s = 0.65 + t * 1.45;
        this.shockwaveRing.scale.setScalar(s);
        mat.opacity = (1 - t) * 0.85;
        this.shockwaveRing.visible = true;
      } else {
        this.shockwaveRing.visible = false;
        mat.opacity = 0;
      }
    }

    this.renderer.render(this.scene, this.camera);
  }

  /**
   * Software-WebGL frame pacing using a WebGL2 fence sync so CPU rendering
   * finishes and yields to browser paint/events before scheduling the next frame.
   */
  scheduleAfterDraw(cb: () => void): number {
    const gl = this.renderer.getContext();
    if (typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext && !this.contextLost) {
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (sync) {
        gl.flush();
        const poll = () => {
          if (this.disposed) {
            gl.deleteSync(sync);
            return;
          }
          const status = gl.getSyncParameter(sync, gl.SYNC_STATUS);
          if (status === gl.UNSIGNALED) {
            window.setTimeout(poll, 5);
          } else {
            gl.deleteSync(sync);
            window.setTimeout(cb, 80);
          }
        };
        return window.setTimeout(poll, 5);
      }
    }
    return window.setTimeout(cb, 80);
  }

  dispose(): void {
    this.disposed = true;
    this.canvas.removeEventListener('webglcontextlost', this.onContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.onContextRestored);
    this.clearPreviousCadResources();
    this.holoMat.dispose();
    this.edgeMat.dispose();
    this.axesHelper.dispose();
    this.renderer.dispose();
  }
}
