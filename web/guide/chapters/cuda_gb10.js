window.SPARK_GUIDE_CHAPTERS.push({
  id: 'cuda-gb10',
  group: '硬件算子与工程实战',
  order: 11,
  title: 'Blackwell GB10 (sm_121a) CUDA 算子优化',
  shortTitle: 'GB10 CUDA 算子优化',
  icon: '🔥',
  status: 'ready',
  readingTime: '14 分钟',
  keywords: ['GB10', 'sm_121a', 'Blackwell', 'mxf8f6f4', 'PDL', 'kExl3GaussLut', '0x0A94', 'SMEM', 'L2', 'fast_math', 'E4M3FN', 'E2M1', 'UE8M0'],
  summary: '聚焦 NVIDIA DGX Spark (GB10 sm_121a) 硬件微架构，拆解 spark-lang 中 6 项硬核 CUDA 优化：原生 mxf8f6f4 MMA、PDL、L1D LUT 提速 3.04×、99 KiB SMEM 约束与精度禁令。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 10</span>
      <span class="pill blue">Blackwell sm_121a · CUDA 13</span>
      <span class="pill green">硬件指令级优化揭秘</span>
    </div>
    <h1>Blackwell GB10 (<code>sm_121a</code>) CUDA 算子优化专题</h1>
    <p class="lead">
      <code>spark-lang</code> 不是拿通用 CUDA 模板勉强凑合，而是每一行 PTX 和内存布局都贴着 <strong>NVIDIA GB10（Blackwell 架构 <code>sm_121a</code>）</strong>
      的物理特性量身打造：128 GB 统一 LPDDR5X、24 MiB L2 Cache、99 KiB 单 CTA 共享内存上限、以及 Blackwell 新增的块缩放微浮点 Tensor Core 指令。
    </p>

    <h2 id="six-tricks">1. 仓库中最值得偷师的 6 项 GB10 算子绝技</h2>
    <div class="card-grid">
      <div class="card">
        <div class="card-kicker">绝技 01 · 原生硬件块缩放 MMA</div>
        <div class="card-title"><code>kind::mxf8f6f4</code> 指令直调</div>
        <p class="card-desc">
          在 <code>moe_prefill_tc.cu:L209</code> 和 <code>tc_gemm.cu</code> 中直接内联 PTX
          <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...ue8m0</code>，把 <code>UE8M0</code> 块缩放直接送进硬件 Tensor Core 管线，零软件乘缩放指令！
        </p>
      </div>
      <div class="card">
        <div class="card-kicker">绝技 02 · 反直觉提速 3.04×</div>
        <div class="card-title">把 EXL3 码本从 <code>__constant__</code> 移到 L1D</div>
        <p class="card-desc">
          见 <code>exl3_codebook.cuh:L8-L10</code>：32 个线程解码随机 EXL3 权重时索引完全发散，放 <code>__constant__</code> 会触发 32 路串行冲突！改放只读全局内存走 <code>__ldg()</code> 命中 L1D，实测 <strong>快了 3.04 倍</strong>！
        </p>
      </div>
      <div class="card">
        <div class="card-kicker">绝技 03 · 跨 Kernel 流水重叠</div>
        <div class="card-title">PDL 程序化依赖启动</div>
        <p class="card-desc">
          见 <code>pdl.cuh</code>：通过 <code>cudaLaunchKernelEx</code> + <code>cudaTriggerProgrammaticLaunchCompletion()</code> + <code>cudaGridDependencySynchronize()</code>，让后继 Kernel（如 <code>w2</code>）在前驱尾部还未完全退场时就提前预热启动。
        </p>
      </div>
      <div class="card">
        <div class="card-kicker">绝技 04 · 魔数 <code>0x0A94</code></div>
        <div class="card-title">冷启动误差直降 3.5×</div>
        <p class="card-desc">
          见 <code>exl3_codebook.cuh:L45-L58</code>：16-bit Row-Trellis 在第 0 列分配 4 bit 冷启动，作者离线穷举出最优初始态 <code>kExl3InitState = 0x0A94</code>，使首列 16 个状态恰好均匀落满高斯分位点（MSE=0.00435）。
        </p>
      </div>
      <div class="card">
        <div class="card-kicker">绝技 05 · 99 KiB SMEM 精准卡位</div>
        <div class="card-title">严控动态共享内存与 Bank Padding</div>
        <p class="card-desc">
          GB10 每 Block 共享内存硬顶 <strong>99 KiB</strong>。例如 <code>csa2_sparse_attn_prefill_tc_kernel</code> 精确算出 <code>kCsa2PrefillDynSmemBytes</code>（520 = 512 + 8 padding 消除 Bank Conflict），并通过 <code>cudaFuncSetAttribute</code> 动态申请，失败则安全回退 Split-K。
        </p>
      </div>
      <div class="card">
        <div class="card-kicker">绝技 06 · 绝对禁止 <code>--use_fast_math</code></div>
        <div class="card-title">精度门禁锁死数值对齐</div>
        <p class="card-desc">
          架构门禁 Gate 5 严禁全局 <code>--use_fast_math</code>：DeepSeek-V4.1 的 RMSNorm 使用 <code>eps = 1e-20</code>、RoPE 用 FP64 预计算、SwiGLU 限幅 <code>limit = 10.0</code>、路由用 <code>sqrtsoftplus</code>，fast-math 会导致次正规数冲零与长链推理发散。
        </p>
      </div>
    </div>

    <div class="code-card">
      <div class="code-header">
        <div class="code-file"><span class="code-lang">CUDA</span> engine/src/kernels/moe_prefill_tc.cu · L209-L226 (Blackwell sm_121a 块缩放 MXFP8 MMA)</div>
        <button class="copy-btn" data-copy>复制</button>
      </div>
      <pre><code>__device__ __forceinline__ void moe_mma_mxf8_m16n8k32(
    float&amp; d0, float&amp; d1, float&amp; d2, float&amp; d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ &gt;= 1200
    // sm_121a 硬件原生完成 16x8x32 FP8 E4M3 矩阵乘 + UE8M0 块缩放因子融合！
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
          "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
#endif
}</code></pre>
    </div>

    <h2 id="microfloat-formats">2. 看懂仓库里三种微浮点编码（MXFP8 / MXFP4 / UE8M0）</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>格式</th><th>位布局</th><th>数值范围与特点</th><th>在仓库中的用途</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>FP8 E4M3FN</strong></td>
            <td>1 sign + 4 exp (bias=7) + 3 man</td>
            <td>最大 <code>448.0</code>，无 Inf，仅 <code>0x7F/0xFF</code> 为 NaN</td>
            <td>Dense / Attention / <code>wo_b</code> 权重、Engram 词表、Prefill 激活与片上 EXL3 反量化目标</td>
          </tr>
          <tr>
            <td><strong>FP4 E2M1</strong></td>
            <td>1 sign + 2 exp + 1 man（16 个离散值）</td>
            <td><code>±{0, 0.5, 1, 1.5, 2, 3, 4, 6}</code>，每字节打包 2 个权重</td>
            <td>官方 543.58B 路由 MoE 权重（3× Spark 无损直跑）与 CSA2 压缩 KV Cache</td>
          </tr>
          <tr>
            <td><strong>UE8M0</strong></td>
            <td>8-bit 纯无符号指数（bias=127）</td>
            <td>表示 <code>2^(u - 127)</code>（<code>u=255</code> 视为 0）；左移 23 位即 IEEE FP32！</td>
            <td>每 32 个元素（或 32×32 块）共享 1 字节缩放因子，硬件零乘法开销</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="widget" id="fpWidget">
      <div class="widget-head">
        <div class="widget-title">🧪 交互实验：微浮点逐位解码器（FP8 E4M3FN / FP4 E2M1 × UE8M0）</div>
        <span class="pill green">与 engram.cpp / orthogonalize.py / quantize_1214.py 逐位一致</span>
      </div>
      <div class="widget-controls">
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="fpFormat">数据类型：</label>
          <select id="fpFormat">
            <option value="e4m3" selected>FP8 E4M3FN (0..255)</option>
            <option value="e2m1">FP4 E2M1 (0..15)</option>
          </select>
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="fpRaw">原始整数码：<strong id="fpRawVal">0x4A (74)</strong></label>
          <input id="fpRaw" type="range" min="0" max="255" step="1" value="74" />
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="fpScale">UE8M0 块缩放：<strong id="fpScaleVal">125 (2^-2)</strong></label>
          <input id="fpScale" type="range" min="115" max="139" step="1" value="125" />
        </span>
      </div>
      <div class="widget-output" id="fpWidgetOut"></div>
    </div>
  `
});
