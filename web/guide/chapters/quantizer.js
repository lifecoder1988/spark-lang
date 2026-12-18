window.SPARK_GUIDE_CHAPTERS.push({
  id: 'quantizer',
  group: '离线工具与存储底座',
  order: 4,
  title: 'Quantizer 量化与打包全解',
  shortTitle: 'Quantizer 原理与代码',
  icon: '⚖️',
  status: 'ready',
  readingTime: '15 分钟',
  keywords: ['quantizer', 'EXL3', 'QTIP', 'Trellis', 'RHT', 'Hadamard', 'Viterbi', 'LDLQ', 'EAQ', 'MXFP4', 'eaq_planner', 'trellis.py', 'quantize_1214'],
  summary: '拆解 spark-lang 离线量化器的两条路线（2× Spark EXL3/QTIP EAQ ~2.85 bpw 与 3× Spark 原生无损 MXFP4），讲透 RHT、Row-Trellis、Viterbi 与 LDLQ 原理及源码。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 03</span>
      <span class="pill blue">tools/quantizer/ + CUDA 加速</span>
      <span class="pill green">2× EXL3 EAQ / 3× Native MXFP4</span>
    </div>
    <h1>Quantizer 量化器：原理、两条拓扑路线与代码精读</h1>
    <p class="lead">
      量化器的任务很明确：在<strong>不牺牲推理智力（代码、数学、工具调用）</strong>的前提下，把 <code>DeepSeek-V4.1-Flash-1214</code>
      的 543.58B 路由 MoE 专家安全塞进 <strong>2× DGX Spark</strong>（每机 ≤ 103 GiB）或 <strong>3× DGX Spark</strong>（无损原生），并流式输出 <code>.spkw</code> / <code>.spke</code>。
    </p>

    <h2 id="two-modes">1. 为什么有两条打包路线？（2× Spark vs 3× Spark）</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>模式</th><th>硬件拓扑</th><th>路由 MoE 精度</th><th>单机常驻权重</th><th>核心策略</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><code>exl3-2x</code></td>
            <td>2× DGX Spark（242 GiB 可用）</td>
            <td><strong>EXL3 / QTIP EAQ（均摊 ~2.78–2.85 bpw）</strong></td>
            <td>~98–100 GiB</td>
            <td>仅压缩 543.58B 路由 MoE；Attention、Shared Experts、Embed、LM Head、MTP <strong>100% 保持官方原生精度</strong>。</td>
          </tr>
          <tr>
            <td><code>native-3x</code> /<br/><code>native-3x-tp3</code></td>
            <td>3× DGX Spark（365 GiB 可用）</td>
            <td><strong>官方无损 MXFP4 (4.25 bpw) + MXFP8</strong></td>
            <td>~98.4–99.1 GiB</td>
            <td>零二次量化！按 EP=3 或 TP=3（<code>w1/w3</code> 行切、<code>w2</code> 32-aligned 列切）直接重排打包进 <code>rank{0,1,2}.spkw</code>。</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h2 id="eaq-planner">2. 第一步：EAQ（专家感知位宽与预算规划）</h2>
    <p>
      朴素均匀 2.5-bit 量化在代码和复杂推理上崩得很惨。<code>tools/quantizer/eaq_planner.py</code>（<code>plan_1214_budget</code>）实现了<strong>分层 + 热点专家敏感度混合位宽</strong>：
    </p>
    <ul>
      <li><strong>绝对保护非专家主干</strong>：Dense Attention + Shared + Embed/Head + Vision（<code>10.46 GiB</code>）与 3 层 DSpark MTP（<code>6.72 GiB</code>）永远不压到 3-bit 以下。</li>
      <li><strong>边界层与桥接层给高位宽</strong>（<code>eaq_planner.py:L109-L111</code>）：前 4 层 Encoder（<code>L0..L3</code>）、CED 桥接层（<code>L19..L20</code>）与末 4 层 Decoder（<code>L36..L39</code>）以及高频热点专家分配 <strong>3.00 bpw</strong>，其余中间层冷专家分配 <strong>2.50–2.75 bpw</strong>（另加每 256 权重 2B FP16 scale = <code>+0.0625 bpw</code> 开销）。</li>
      <li><strong>自动预算搜索</strong>（<code>L123-L147</code>）：从高到低遍历候选档位 <code>(275,300) → (250,300) → (250,275) → (225,275)</code>，挑出满足 <code>per_rank ≤ max_per_rank_gib (103.0 GiB)</code> 的最高智力档位。</li>
    </ul>

    <div class="widget" id="eaqWidget">
      <div class="widget-head">
        <div class="widget-title">🎛 交互模拟：EAQ 内存预算规划器（对应 eaq_planner.py）</div>
        <span class="pill green">单机权重红线 ≤ 103.0 GiB</span>
      </div>
      <div class="widget-controls">
        <label>模式：</label>
        <select id="eaqMode">
          <option value="exl3-2x" selected>exl3-2x (2× DGX Spark)</option>
          <option value="native-3x">native-3x (3× DGX Spark 无损 MXFP4)</option>
        </select>
        <label id="eaqBpwLabel">目标均摊位宽：<strong id="eaqBpwVal">2.85</strong> bpw</label>
        <input id="eaqBpwSlider" type="range" min="2.45" max="3.05" step="0.05" value="2.85" />
      </div>
      <div class="widget-output" id="eaqWidgetOut"></div>
    </div>

    <h2 id="exl3-math">3. 第二步：EXL3 / QTIP 量化核心原理（3 板斧）</h2>
    <p>
      为什么 EXL3/QTIP 能在 2.75–2.85 bpw 做到接近无损？核心代码全部在 <code>tools/quantizer/trellis.py</code>（且与 CUDA 解码器 <code>engine/include/spark/exl3_codebook.cuh</code> &amp; <code>quant_gemv.cu</code> 逐位严格对齐），包含三步：
    </p>

    <div class="diagram-box">
      <div class="diagram-title">单个 16×16 Tile（256 权重）的 EXL3 编码流程</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">STEP 1 · 消除离群值</div>
          <div class="step-title">2D RHT 随机旋转</div>
          <div class="step-desc">对权重乘以随机 ±1 符号向量 <code>su, sv</code> 再做双向 16 点 Walsh-Hadamard 变换，把极端异常值抹平为标准高斯分布。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">STEP 2 · 误差反馈（可选）</div>
          <div class="step-title">Block-LDL (LDLQ)</div>
          <div class="step-desc">利用校准集输入 Hessian <code>H = XᵀX + λI</code> 做块 Cholesky/LDL 分解，把已量化列的误差补偿到未量化列。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">STEP 3 · 矢量网格编码</div>
          <div class="step-title">Row-Trellis + Viterbi</div>
          <div class="step-desc">将每行 16 个权重视为 16-bit 滑窗移位寄存器状态链，经 Knuth 哈希查 <code>Φ⁻¹</code> 高斯码本，用 Viterbi 动态规划搜全局最优位流。</div>
        </div>
      </div>
    </div>

    <div class="formula-box">
      # 1. 16×16 块 2D 随机 Hadamard 变换（正交可逆：H₁₆ · H₁₆ᵀ = I）<br/>
      W_rot = H₁₆ · diag(su) · W · diag(sv) · H₁₆ᵀ<br/><br/>
      # 2. 16-bit 滑窗 Trellis 状态转移 &amp; Knuth 乘法哈希 → 256 项高斯分位数码本<br/>
      state_{t} = ((state_{t-1} &lt;&lt; k_t) | sym_t) &amp; 0xFFFF<br/>
      idx       = ((state_t * 2654435761) &gt;&gt; 24) &amp; 0xFF<br/>
      w_hat     = scale_fp16 * Φ⁻¹((idx + 0.5) / 256)
      <span class="f-note">精妙之处：传统标量量化每个权重只能取 2^b 个离散点；Trellis 滑窗让当前权重码值依赖前几个权重的位流历史，即使只给 2.5 或 2.75 bit/权重，也能在 256 个高斯分位点中搜出高维最优矢量近似，且推理时 GPU Warp 仅需一次移位+整数乘法就能解码！</span>
    </div>

    <div class="code-card">
      <div class="code-header">
        <div class="code-file"><span class="code-lang">Python</span> tools/quantizer/trellis.py · L57-L87 &amp; L157-L180</div>
        <button class="copy-btn" data-copy>复制</button>
      </div>
      <pre><code># 预计算 65536 个 16-bit Trellis 状态 -> 高斯分位数解码表（与 CUDA exl3_codebook.cuh 逐位一致）
GAUSS_CODEBOOK_256 = np.array([_norm_cdf_inv((i + 0.5) / 256.0) for i in range(256)], dtype=np.float32)
_STATES_16 = np.arange(65536, dtype=np.uint32)
_HASH_IDX = ((_STATES_16 * np.uint32(2654435761)) &gt;&gt; np.uint32(24)) &amp; np.uint32(0xFF)
STATE16_TO_VAL = GAUSS_CODEBOOK_256[_HASH_IDX]

def decode_trellis_tile(tile_bytes_arr, scale: float, bpw_x100: int) -&gt; np.ndarray:
    """16 行独立的 16-step Row-Trellis 解码（支持 2.00/2.25/2.50/2.75/3.00/3.50/4.00 bpw）"""
    row_bits = (16 * bpw_x100) // 100
    out = np.empty((16, 16), dtype=np.float32)
    for r in range(16):
        # 取出第 r 行的位流 rword（前载位分配 exl3_col_bit_offset 保证开头状态快速收敛）
        state = EXL3_INIT_STATE  # 0x0A94
        prev_bit = 0
        for c in range(16):
            next_bit = exl3_col_bit_offset(c + 1, row_bits)
            kbits = next_bit - prev_bit
            sym = (rword &gt;&gt; prev_bit) &amp; ((1 &lt;&lt; kbits) - 1)
            prev_bit = next_bit
            state = ((state &lt;&lt; kbits) | sym) &amp; 0xFFFF
            out[r, c] = scale * STATE16_TO_VAL[state]
    return out</code></pre>
    </div>

    <h2 id="streaming-pipeline">4. 第三步：流式全量量化管线与工程细节</h2>
    <p>全模型 543B 专家如果一次性加载会直接爆内存，<code>tools/quantizer/quantize_1214.py</code> 做了非常扎实的工程化拆解：</p>
    <ol>
      <li><strong>按分片单次打开 + 主动驱逐页缓存</strong>（<code>L279-L335</code>）：读取 <code>model.safetensors.index.json</code> 后按 shard 分组，每个分片只开一次，读完调用 <code>POSIX_FADV_DONTNEED</code>；跳过 <code>.engram.embed.</code>（交给 <code>pack-engram</code>）。</li>
      <li><strong>MXFP4 精确解包</strong>（<code>L35-L54</code>）：把官方 4-bit E2M1 查表 <code>FP4_LUT</code> 乘以 <code>UE8M0</code>（32 权重共用 1 字节指数）还原为 FP32，再送入 EXL3 编码。</li>
      <li><strong>CUDA 加速桥接</strong>（<code>tools/quantizer/cuda_bridge.py</code> + <code>engine/src/quantizer/exl3_cuda_quant.cu</code>）：Viterbi 搜索在 Python 上太慢，项目通过 C API（<code>exl3_quant_capi.h</code>）直接把 16×16 Tile 编码卸载到 GB10 GPU，速度提升上百倍。</li>
      <li><strong>按层/按专家断点续跑</strong>（<code>L370-L388</code>）：每个专家量化完把 <code>.tiles / .scales / .aux / .json</code> 缓存进 <code>.ckpt_cache/L{lid}/</code>，支持 <code>--layers 0-19</code> 分机并行跑完再一键拼装成最终 <code>rank*.spkw</code>。</li>
      <li><strong>EP=2 ↔ TP=2 极速离线重排</strong>：<code>tools/quantizer/repack_ep_to_tp.cpp</code>（纯 C++ 零 CUDA 工具）可以直接把 2× Spark 已打包好的 EP=2 <code>.spkw</code> 零重定量重排为负载均衡的 TP=2（<code>local_inter=1152</code>），无需重新读取 HF 原始权重；3× Spark TP=3 则由 <code>pack-native --mode native-3x-tp3</code> 一步直出。</li>
    </ol>
  `
});
