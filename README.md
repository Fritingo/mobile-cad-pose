# Mobile Browser 6-DoF CAD Object Pose Estimation & Tracking

> **100% Client-Side** — 純瀏覽器端即時 6-DoF CAD 物件姿態估計與手持旋轉追蹤系統，使用單一 RGB 攝影機或影片即可對任意使用者上傳的 `.glb` 3D 模型進行定位與追蹤。
>
> 核心技術棧：**Rust Burn `0.22.1` (WebGPU + WASM SIMD CPU 雙後端)** · **`LingBot-Vision-Small` (`ViT-S/16`)** · **WASM `+simd128` 幾何追蹤** · **Three.js 全息鎖定特效**

![PS5 DualSense WebGPU Lock-On Demo](docs/demo_locked_webgpu.png)

---

## 系統架構流程

```mermaid
flowchart LR
    A["上傳 / 內建 CAD (.glb)"] --> B["42 視角離屏渲染 (RGB + 16-bit 線性深度)"]
    B --> C["LingBot-Vision-Small 特徵提取 + 反投影 3D 表面點"]
    C --> D["LBT1 預烘焙 (.bin) / IndexedDB v2 快取"]

    E["手機相機 / 示範影片"] --> F["低頻 6-DoF 重定位 (Web Worker)"]
    D --> F
    F --> G["Dense Patch 餘弦比對 + LO-RANSAC (P3P + SQPnP)"]
    G --> H["0 誤差種子重投影"]
    H --> I["30 FPS WASM SIMD 光流 + Huber se(3) GN + SE(3) One-Euro"]
    I --> J["60 FPS Three.js 全息鎖定 AR 疊合與角度 HUD"]
    I -- "Inlier 不足 / LOST" --> F
```

---

## 核心關鍵技術方法 (Key Technical Methods)

### 1. 純 Rust Burn (`0.22.1`) 手寫 `LingBot-Vision-Small` (`ViT-S/16`) — 零 ONNX Runtime
- **Patch Embedding 改寫**：將 `Conv2d(3, 384, k=16, s=16)` 改寫為純張量 `reshape/permute`（`[B, 3, 224, 224] -> [B, 196, 768]`）接 `Linear(768, 384)`，避開 WebGPU Conv2d 排程開銷，並於權重載入時預先 `unsqueeze` 權重與 bias。
- **精準 Axial 2D RoPE**：嚴格對齊 `Robbyant/lingbot-vision` 原始碼實作（`base = 100.0`、`normalize_coords = "separate"`、`periods[k] = 100^(2k/32)`、split-half `rotate_half = cat([-x2, x1])`），於 FP32 靜態預計算並**僅套用於 196 個空間 patch tokens**（保留 1 CLS + 4 register/storage tokens 不旋轉）。
- **`LinearKMaskedBias` 與混合精度保護**：匯出階段將 `qkv.bias * qkv.bias_mask` 預烘焙（K 區 `[384:768]` 精準歸零）；支援 `f16` Linear 權重儲存與計算，並將 **RoPE、`LayerNorm (eps = 1e-5)`、顯式 `Q@K^T -> f32 Softmax -> @V` 與 `LayerScale`** 嚴格保持在 **FP32**。
- **雙後端自動切換（WebGPU + WASM SIMD CPU）**：
  - 優先以非同步 `try_init_setup_async` 初始化 WebGPU（禁用 `autotune` 防止行動端冷啟動卡死，移除 WASM `burn-fusion` 避免單執行緒圖搜尋瓶頸）。
  - 若瀏覽器無 WebGPU adapter（例如部分桌面/行動瀏覽器），自動無縫切換至 **`Burn Flex + WASM +simd128`** 真實 CPU 推論（實測單次僅 **~`350 ms`**，徹底取代假資料 `mock`）。

![WASM SIMD CPU Fallback](docs/demo_locked_cpu.png)

### 2. 42 視角正二十面體 CAD 模板庫與 `LBT1` 壓縮格式
- 以 Three.js WebGL2 離屏渲染 42 個正二十面體細分視角（中性灰棚燈 `#6b7280` + 三點打光 + 緊密構圖 `0.85` 縮小合成與真實影片的 domain gap）。
- 使用自訂 **16-bit 線性深度 Shader** 解碼正深度 $Z$，並反投影回 CAD 3D 表面點座標。
- 定義緊湊的 **`LBT1` 二進位預烘焙格式**（FP16 量化特徵 + FP32 3D 點，每個預設模型僅 **`1.4 – 2.6 MB`**），搭配 **IndexedDB `v2`** 快取（嚴禁快取 mock 結果），達成秒開載入。

### 3. 粗到細 Dense Patch 比對與強健 6-DoF PnP
- 先以全域餘弦相似度篩選 Top-6 模板視角，再進行 `[196, M_v]` 密集餘弦矩陣 Mutual Nearest-Neighbor 比對（匹配不足 8 點時自動啟用 Lowe ratio `< 0.90` fallback）。
- **LO-RANSAC（`lambda-twist` P3P + `sqpnp`）**：依 `14×14` patch 解析度動態縮放 inlier 門檻 `(roi_size / 14 * 0.75).clamp(6, 24)` px。
- **Huber-weighted `se(3)` Gauss-Newton 精煉**：左擾動 $T \leftarrow \exp(\hat{\xi})T$，純棧上 `6×6` 矩陣（`nalgebra`）零堆分配。

### 4. 零配置 30 FPS WASM SIMD 追蹤與 `SE(3)` 平滑
- **`+simd128` 向量化 RGBA → Grayscale** 與金字塔 Lucas-Kanade 光流 + Forward-Backward 一致性檢驗（`optical-flow-lk`）。
- **0 誤差種子重投影（Re-projected Inlier Seeding）**：重定位成功後將 3D inlier 點以精煉姿態重新投影到影像平面作為光流初始點，解決粗網格誤差導致追蹤第 1 幀即 `LOST` 的問題。
- **`SE(3)` One-Euro Filter**：結合 $\mathbb{R}^3$ 自適應截止頻率與 $SO(3)$ log-map 角速度 + Quaternion Slerp。
- **Zero-Lag 影片對齊**：示範影片觸發重定位時自動暫停於當前幀，鎖定成功後立刻恢復播放，避免推論期間跳幀造成光流斷裂。

### 5. 座標系轉換與行動瀏覽器安全設計
- **OpenCV 相機座標系**（`+X right, +Y down, +Z forward`）轉 **Three.js**（`+X right, +Y up, -Z forward`）採用正交矩陣 $S = \operatorname{diag}(1, -1, -1)$ 進行 **camera-only** 轉換：
  $$R_{\text{GL}} = S R_{\text{CV}}, \quad t_{\text{GL}} = S t_{\text{CV}}$$
  保持 CAD 物件座標不翻轉。
- `<video playsinline muted autoplay>` + `facingMode: { ideal: "environment" }`、等比例相機內參 $f_x = f_y = 0.8 \max(W, H)$、Worker 互斥佇列防止 Rust aliasing panic、Zero-Copy RGBA `Transferable` 與權重 `ArrayBuffer` 載入後即釋放。

### 6. AR 目標鎖定視覺特效
- 全息 Fresnel + 動態掃描線著色器、青色 `EdgesGeometry` 邊線、8 個翡翠綠 3D OBB 括號、鎖定脈衝光環。
- 2D `#fx-canvas` 即時繪製光流追蹤中的翡翠綠特徵點與浮動 **`LOCKED • <目標> • P/Y/R`** 標籤。
- 內建 `Pitch（俯仰）/ Yaw（偏航）/ Roll（翻滾）`（YXZ 歐拉角）即時角度面板與「歸零角度 (Zero)」相對測量功能。

---

## 驗證數據與效能基準

### 數值與單元驗證（Gates 1–3）
| 驗證項目 | 結果 |
|---|---|
| `LingBot-Vision-Small` FP32 `block0_q_rot` (vs PyTorch) | max abs diff `4.196e-5`（max mag `69.47`，相對誤差 `~6.0e-7`） |
| `LingBot-Vision-Small` FP32 `final_patch_tokens` | max abs diff `1.931e-5` · mean cosine sim **`1.000000`** |
| `LingBot-Vision-Small` MixedF16 `final_patch_tokens` | mean cosine sim **`0.999998`** |
| `pose-tracker` LO-RANSAC + Huber GN（30% 外點雜訊） | 旋轉誤差 **`0.0667°`** · 平移誤差 **`0.0167%`** · 6/6 通過 |

### 實機 Chrome 效能（RTX 4070 Ti SUPER · `dualsense_demo.mp4`）
| 模式 | 推論後端 | 單次 ViT (`vit_ms`) | 光流追蹤 (`track_ms`) | 追蹤狀態 |
|---|---|---|---|---|
| **WebGPU** | `webgpu-f16` | `2,907.5 ms` | **`3.2 ms`** | **`TRACKING` · Inliers `21 (100%)`** |
| **無 WebGPU (`--disable-gpu`)** | **`wasm-simd-f32`** | **`349.8 ms`** | **`2.0 ms`** | 真實 CPU 推論自動切換（0 `mock`） |

---

## 內建 3D 目標清單與示範影片
- **示範影片**：`web/public/demos/dualsense_demo.mp4`（`DualSense Wireless Controller | PS5`）
- **預設 3D 模型**（附預烘焙 `LBT1` 42 視角模板）：
  - `PS5 DualSense 搖桿`（`playstation_5_dualsense.glb` / `dualsense_v2.bin`）
  - `可樂罐 (Cola Can)`（`cola_can.glb` / `cola_can_v2.bin`）
  - `可口可樂瓶 (Coca-Cola Bottle)`（`coca-cola_bottle.glb` / `coca_cola_bottle_v2.bin`）
- 支援上傳任意自訂 `.glb` 模型並提供 `Auto / m / cm / mm` 單位比例與 BBox 顯示。

---

## 目錄結構

```text
mobile-cad-pose/
├── Cargo.toml                  # Rust workspace + release 優化設定
├── .cargo/config.toml          # WASM +simd128 與 Windows GNU ld.lld 設定
├── scripts/                    # env.ps1 / build_all.ps1
├── py_tools/                   # uv 管理：export_vits.py & ARCHITECTURE.md
├── crates/
│   ├── lingbot-vit/            # 手寫 Burn 0.22.1 ViT-S/16 + Axial 2D RoPE
│   ├── pose-tracker/           # WASM SIMD 幾何追蹤 (LK / P3P / SQPnP / Huber GN / One-Euro)
│   └── web-engine/             # 統一 wasm-bindgen Worker 引擎 + 模板比對器
├── web/
│   ├── public/demos/           # 示範影片、3 個 .glb 預設模型與預烘焙 LBT1 .bin 模板
│   └── src/                    # Vite + TypeScript + Three.js 前端與 AR 特效
└── docs/                       # README 實機驗證截圖
```

---

## 快速開始 (Quick Start)

### 1. 匯出模型權重（`.safetensors`）
```powershell
cd py_tools
uv run python export_vits.py
Copy-Item artifacts\lingbot_vits_f16.safetensors ..\web\public\models\
Copy-Item artifacts\lingbot_vits_f32.safetensors ..\web\public\models\
```

### 2. 編譯 WASM 引擎與前端
```powershell
. .\scripts\env.ps1
.\scripts\build_all.ps1
```

### 3. 啟動 HTTPS 開發伺服器（支援手機 `getUserMedia`）
```powershell
cd web
npm run dev
```
打開終端機顯示的 `https://localhost:5173/`（附加 `?autotest=1` 可執行合成基準測試）。
