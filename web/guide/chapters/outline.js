window.SPARK_GUIDE_CHAPTERS.push({
  id: 'outline',
  group: '总览与地图',
  order: 1,
  title: '全栈导读大纲',
  shortTitle: '导读大纲与架构地图',
  icon: '🗺',
  status: 'ready',
  readingTime: '8 分钟',
  keywords: ['大纲', 'architecture', 'DAG', 'DeepSeek-V4.1', 'DGX Spark', '阅读顺序', '总览'],
  summary: '从 763B 参数模型出发，理解 spark-lang 的 7 层无环架构、双拓扑设计以及循序渐进的源码阅读路线。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">总览</span>
      <span class="pill blue">763B 参数</span>
      <span class="pill green">2× / 3× DGX Spark (GB10 sm_121a)</span>
    </div>
    <h1>spark-lang 源码导读大纲</h1>
    <p class="lead">
      <code>spark-lang</code> 是专为 <strong>NVIDIA DGX Spark（GB10, 128 GB 统一内存, 双口 ConnectX-7 RoCE v2）</strong>
      从零编写的 C++20 / CUDA 13 推理引擎与离线工具链，用于高效运行 <strong>DeepSeek-V4.1-Flash-1214</strong>。
      本导读站采用模块化结构，会随着你的阅读逐步完善每一块专题。
    </p>

    <div class="kpi-strip">
      <div class="kpi"><div class="kpi-val">763 B</div><div class="kpi-label">总参数量（含 543.6B 路由 MoE）</div></div>
      <div class="kpi"><div class="kpi-val">189.1 GiB</div><div class="kpi-label">Engram 条件记忆表（常驻 NVMe）</div></div>
      <div class="kpi"><div class="kpi-val">≤ 103 GiB</div><div class="kpi-label">单台 DGX Spark 权重红线</div></div>
      <div class="kpi"><div class="kpi-val">7 层 DAG</div><div class="kpi-label">链接器强制单向依赖分层</div></div>
    </div>

    <h2 id="big-picture">1. 一张图看懂整个仓库在做什么</h2>
    <p>
      官方 HF 仓库中的 <code>DeepSeek-V4.1-Flash-1214</code> 原始体积超过 <strong>475 GiB</strong>（其中路由 MoE 269 GiB、MTP 6.7 GiB、Dense/Vision 10.5 GiB、Engram 词表 189.1 GiB）。
      而 2 台或 3 台 DGX Spark 每台仅有 <strong>128 GB CPU+GPU 统一内存</strong>（扣除系统与 KV Cache，单机权重预算约 <code>98–103 GiB</code>）。
      因此整个仓库拆成<strong>离线准备层（Python <code>tools/</code>）</strong>与<strong>在线分布式引擎（C++/CUDA <code>engine/</code>）</strong>两半协同工作：
    </p>

    <div class="diagram-box">
      <div class="diagram-title">端到端数据流：从官方 HF Safetensors 到多机 Spark 推理</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">STEP 01 · 离线量化/打包</div>
          <div class="step-title">tools/quantizer/</div>
          <div class="step-desc">流式读取 48 个 safetensors，2 机走 EXL3/QTIP EAQ (~2.85 bpw)，3 机走原生无损 MXFP4，输出 <code>rank*.spkw</code>。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">STEP 02 · Engram 剥离</div>
          <div class="step-title">pack-engram &amp; meta</div>
          <div class="step-desc">将 L1 &amp; L14 共 189 GiB Engram 表打包为 264 B/行 <code>.spke</code>，并导出 <code>engram_meta.bin</code> 哈希元数据。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">STEP 03 · 侧挂去审查</div>
          <div class="step-title">tools/abliterate/</div>
          <div class="step-desc">流式提取 Concept-Cone 拒绝锥，保范正交投影 <code>wo_b</code>（KL ≤ 0.02），产出轻量化 <code>.spko</code> Overlay。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">STEP 04 · 在线推理引擎</div>
          <div class="step-title">engine/ (spark-infer)</div>
          <div class="step-desc">单 Slab 加载 <code>.spkw</code> + 融合 <code>.spko</code> + 异步 NVMe 查 <code>.spke</code> + RoCE v2 RDMA 通信 + OpenAI SSE 服务。</div>
        </div>
      </div>
    </div>

    <h2 id="seven-layers">2. 引擎 7 层静态库架构（单向 DAG）</h2>
    <p>
      <code>engine/CMakeLists.txt</code> 与 <code>scripts/arch_gate.py</code> 共同强制了严格的无环分层，阅读源码时<strong>从下往上或从上往下都不会遇到循环依赖</strong>：
    </p>
    <div class="diagram-box">
      <div class="dag-stack">
        <div class="dag-layer">
          <div class="dag-badge">Layer 4 · 控制与接入</div>
          <div class="dag-items">
            <span class="dag-chip">spark_server</span>
            <span class="dag-chip">http_server.cpp</span>
            <span class="dag-chip">http_codec.cpp</span>
            <span class="dag-chip">cluster_control.cpp</span>
          </div>
        </div>
        <div class="dag-layer">
          <div class="dag-badge">Layer 3 · 模型编排</div>
          <div class="dag-items">
            <span class="dag-chip">spark_model</span>
            <span class="dag-chip">model_init.cpp</span>
            <span class="dag-chip">model_generate.cpp</span>
            <span class="dag-chip">model_batch.cpp</span>
            <span class="dag-chip">model_layers.cpp</span>
            <span class="dag-chip">model_dspark.cpp</span>
            <span class="dag-chip">vision_encoder.cpp</span>
          </div>
        </div>
        <div class="dag-layer">
          <div class="dag-badge">Layer 2 · 存储/算子/通信</div>
          <div class="dag-items">
            <span class="dag-chip">spark_storage (spkw_format.cpp)</span>
            <span class="dag-chip">spark_kernels (csa2 / moe / tc_gemm)</span>
            <span class="dag-chip">spark_comm (rdma_comm / tcp_comm)</span>
          </div>
        </div>
        <div class="dag-layer">
          <div class="dag-badge">Layer 1 · 纯 CPU 零 CUDA</div>
          <div class="dag-items">
            <span class="dag-chip">spark_base</span>
            <span class="dag-chip">engram.cpp</span>
            <span class="dag-chip">radix_cache.cpp</span>
            <span class="dag-chip">runtime_config.cpp</span>
            <span class="dag-chip">tokenizer.cpp</span>
            <span class="dag-chip">tool_parser.cpp</span>
          </div>
        </div>
        <div class="dag-layer">
          <div class="dag-badge">Layer 0 · 纯头文件 ABI</div>
          <div class="dag-items">
            <span class="dag-chip">spkw_abi.hpp</span>
            <span class="dag-chip">config.hpp</span>
            <span class="dag-chip">log.hpp</span>
            <span class="dag-chip">json_lite.hpp</span>
            <span class="dag-chip">exl3_quant_capi.h</span>
          </div>
        </div>
      </div>
    </div>

    <h2 id="curriculum">3. 全站 14 大专题路线图（全部已上线）</h2>
    <p>从底层容器与离线工具，到推理主干、GB10 硬件算子、服务层、多模态与术语字典，点击任意卡片即可直达精读：</p>

    <div class="card-grid">
      <div class="card clickable" data-goto="engram">
        <div class="card-kicker">专题 01 · 离线与存储</div>
        <div class="card-title">🧠 Engram 条件记忆</div>
        <p class="card-desc">词源与发明者（DeepSeek-AI &amp; 北大）、O(1) 滚动 N-gram 哈希、NVMe O_DIRECT 异步预取与门控注入代码精读。</p>
      </div>
      <div class="card clickable" data-goto="containers">
        <div class="card-kicker">专题 02 · 离线与存储</div>
        <div class="card-title">📦 二进制容器体系</div>
        <p class="card-desc">深入 <code>.spkw</code> / <code>.spko</code> / <code>.spke</code> / <code>SPKM0001</code> 的 4096B 页对齐字节布局与单 Slab 零双倍内存加载。</p>
      </div>
      <div class="card clickable" data-goto="quantizer">
        <div class="card-kicker">专题 03 · 离线与存储</div>
        <div class="card-title">⚖️ Quantizer 量化器</div>
        <p class="card-desc">EAQ 预算规划、16×16 RHT + Row-Trellis Viterbi + LDLQ 二阶误差反馈，对比 2× EXL3 与 3× 原生 MXFP4。</p>
      </div>
      <div class="card clickable" data-goto="abliterate">
        <div class="card-kicker">专题 04 · 离线与存储</div>
        <div class="card-title">🧭 Abliterate 去审查</div>
        <p class="card-desc">多方向 Concept-Cone、Biprojection 保护智力、保范正交投影 <code>wo_b</code> 与 KL ≤ 0.02 硬熔断。</p>
      </div>
      <div class="card clickable" data-goto="prefill">
        <div class="card-kicker">专题 05 · 推理核心</div>
        <div class="card-title">🚀 Prefill 预填充全链路</div>
        <p class="card-desc">RadixPrefixCache 前缀复用、128 MiB 动态分块、EXL3/MXFP4 分组 Tensor Core MoE 与 CSA2 稀疏预填充。</p>
      </div>
      <div class="card clickable" data-goto="decoding">
        <div class="card-kicker">专题 06 · 推理核心</div>
        <div class="card-title">⚡ Decoding 解码全链路</div>
        <p class="card-desc">分段 CUDA Graph 跨层折叠、双流共享专家重叠、CSA2 Split-K、Copy-Drafter、DSpark 投机与连续批处理。</p>
      </div>
      <div class="card clickable" data-goto="csa2-mhc">
        <div class="card-kicker">专题 07 · 推理核心</div>
        <div class="card-title">🔬 CSA2 注意力与 mHC</div>
        <p class="card-desc">4-stream Single-Pass mHC（20 步 Sinkhorn）、滑窗 128 + 两级 Indexer + 仅 4 层 <code>kv_source</code> FP4 压缩 KV。</p>
      </div>
      <div class="card clickable" data-goto="rdma">
        <div class="card-kicker">专题 08 · 推理核心</div>
        <div class="card-title">🌐 RoCE v2 RDMA 集群</div>
        <p class="card-desc">2 机双轨 400GbE、3 机无交换机三角 1-RTT 融合 <code>add3</code>、权重并行切分矩阵与零空转控制面。</p>
      </div>
      <div class="card clickable" data-goto="dspark">
        <div class="card-kicker">专题 09 · 推理核心</div>
        <div class="card-title">🎯 DSpark MTP 深潜</div>
        <p class="card-desc">4 目标层特征捕获、Noise 块并行草稿、128 专家 MTP、Markov 偏置与 <code>p_cum</code> 边际最优停步。</p>
      </div>
      <div class="card clickable" data-goto="cuda-gb10">
        <div class="card-kicker">专题 10 · 硬件与实战</div>
        <div class="card-title">🔥 GB10 CUDA 算子优化</div>
        <p class="card-desc"><code>sm_121a</code> 原生 <code>mxf8f6f4</code> MMA、PDL、L1D 码本提速 3.04×、<code>0x0A94</code> 初始态与微浮点逐位解码器。</p>
      </div>
      <div class="card clickable" data-goto="memory-tuning">
        <div class="card-kicker">专题 11 · 硬件与实战</div>
        <div class="card-title">📊 内存账本与调优对齐</div>
        <p class="card-desc">128 GB 统一内存互动账本、<code>RuntimeConfig</code> 开关速查、<code>dump-logits</code> 对齐与 7 条架构硬门禁。</p>
      </div>
      <div class="card clickable" data-goto="serving">
        <div class="card-kicker">专题 12 · 硬件与实战</div>
        <div class="card-title">🔌 OpenAI 服务与受限解码</div>
        <p class="card-desc">纯 C++ HTTP/SSE 网关、DSML <code>ToolStreamParser</code> 防标签撕裂状态机与 JSON Schema 下推自动机。</p>
      </div>
      <div class="card clickable" data-goto="vision">
        <div class="card-kicker">专题 13 · 硬件与实战</div>
        <div class="card-title">🖼 多模态 Vision 与图像流</div>
        <p class="card-desc">内建 PNG/JPEG 解码、独立 <code>vision.spkw</code> 侧挂、32 层 ViT + 3×3 Aligner 与 <code>image_mask</code> 四处隔离红线。</p>
      </div>
      <div class="card clickable" data-goto="glossary">
        <div class="card-kicker">专题 14 · 随时查阅</div>
        <div class="card-title">📖 全站术语速查表</div>
        <p class="card-desc">28 个核心缩写与专有名词（CED / mHC / CSA2 / EAQ / UE8M0 / PDL / Concept Cone 等）分类检索字典。</p>
      </div>
    </div>

    <h2 id="reading-order">4. 推荐阅读顺序（怎么高效读懂这份代码）</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>阶段</th><th>目标</th><th>核心文件</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>阶段 A：数据底座</strong></td>
            <td>先看懂数据是怎么存、怎么切分、怎么进内存的</td>
            <td><code>engine/include/spark/spkw_abi.hpp</code> → <code>tools/common/spkw_io.py</code> → <code>engine/src/spkw_format.cpp</code></td>
          </tr>
          <tr>
            <td><strong>阶段 B：离线加工</strong></td>
            <td>理解权重压缩、Engram 拆表与 <code>.spko</code> 生成</td>
            <td><code>tools/quantizer/eaq_planner.py</code> → <code>trellis.py</code> → <code>quantize_1214.py</code> → <code>tools/abliterate/orthogonalize.py</code></td>
          </tr>
          <tr>
            <td><strong>阶段 C：请求主干</strong></td>
            <td>顺着 CLI/HTTP 入口跟完一次 Prefill + Decode</td>
            <td><code>engine/src/main.cpp</code> → <code>model_init.cpp</code> → <code>model_generate.cpp</code> → <code>model_layers.cpp</code></td>
          </tr>
          <tr>
            <td><strong>阶段 D：热点算子与集群</strong></td>
            <td>针对瓶颈下钻 CUDA Kernel 与 RoCE v2 通信</td>
            <td><code>engine/src/kernels/csa2_attn.cu</code>、<code>moe_prefill_tc.cu</code>、<code>engine/src/comm/rdma_comm.cpp</code></td>
          </tr>
        </tbody>
      </table>
    </div>
  `
});
