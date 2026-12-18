window.SPARK_GUIDE_CHAPTERS.push({
  id: 'memory-tuning',
  group: '硬件算子与工程实战',
  order: 12,
  title: '128 GB 统一内存账本、调优与对齐实战',
  shortTitle: '内存账本与调优对齐',
  icon: '📊',
  status: 'ready',
  readingTime: '13 分钟',
  keywords: ['内存', '128 GB', '104 GiB', '112 GiB', 'RuntimeConfig', 'SPARK_PROFILE', 'dump-logits', 'arch_gate', 'wing check', 'Parity', 'OOM'],
  summary: '把单台 128 GB DGX Spark 的每一 GiB 内存算明白，掌握 RuntimeConfig 全部调优开关、SPARK_PROFILE 性能剖析、数值对齐测试与 7 条架构硬门禁。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 11</span>
      <span class="pill blue">统一内存红线 · 环境变量总表</span>
      <span class="pill green">Parity 对齐 + 7 项架构硬门禁</span>
    </div>
    <h1>128 GB 统一内存账本、调优与数值对齐实战</h1>
    <p class="lead">
      在 NVIDIA DGX Spark 上，CPU 与 GPU 共享 128 GB 统一物理内存（Linux 可用约 <code>121.69 GiB</code>）。
      一旦超出 <code>112 GiB</code> 就会触发统一内存换页雪崩甚至 OOM Kill。本节把内存账本、全部调优开关和验证工具链一次讲全。
    </p>

    <div class="kpi-strip">
      <div class="kpi"><div class="kpi-val">≤ 104 GiB</div><div class="kpi-label">单机常驻权重硬红线</div></div>
      <div class="kpi"><div class="kpi-val">≤ 112 GiB</div><div class="kpi-label">含 KV / 激活 / CUDA Graph 峰值 RSS</div></div>
      <div class="kpi"><div class="kpi-val">≥ 6 GiB</div><div class="kpi-label">Linux 内核与系统安全余量</div></div>
      <div class="kpi"><div class="kpi-val">7 Gates</div><div class="kpi-label">arch_gate.py 零容忍架构门禁</div></div>
    </div>

    <h2 id="memory-ledger">1. 128 GB 统一内存互动账本</h2>
    <p>拖动下方配置参数，实时核对单台 DGX Spark 在不同拓扑、上下文长度、并发槽位与缓存配置下的真实内存水位：</p>

    <div class="widget" id="memWidget">
      <div class="widget-head">
        <div class="widget-title">🧮 交互实验：单台 DGX Spark 121.7 GiB 统一内存账本</div>
        <span class="pill green">红线：权重 ≤ 104 GiB · 总峰值 ≤ 112 GiB</span>
      </div>
      <div class="widget-controls">
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="memTopo">拓扑权重：</label>
          <select id="memTopo">
            <option value="99.06" selected>3× Spark Native-TP3 (99.06 GiB)</option>
            <option value="98.40">3× Spark EP=3 (98.40 GiB)</option>
            <option value="98.80">2× Spark EXL3 ~2.85 bpw (98.80 GiB)</option>
          </select>
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="memRadix">RadixCache：<strong id="memRadixVal">2048</strong> MiB</label>
          <input id="memRadix" type="range" min="0" max="8192" step="512" value="2048" />
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="memEngram">Engram 缓存(×2表)：<strong id="memEngramVal">512</strong> MiB/表</label>
          <input id="memEngram" type="range" min="128" max="2048" step="128" value="512" />
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="memBatch">MAX_BATCH 槽位：<strong id="memBatchVal">4</strong></label>
          <input id="memBatch" type="range" min="1" max="8" step="1" value="4" />
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="memVision">挂接 vision.spkw：</label>
          <select id="memVision">
            <option value="0" selected>不加载 (纯文本)</option>
            <option value="1.1">加载 (~1.1 GiB)</option>
          </select>
        </span>
      </div>
      <div class="widget-output" id="memWidgetOut"></div>
    </div>

    <h2 id="runtime-knobs">2. <code>RuntimeConfig</code> 环境变量分类速查（<code>runtime_config.hpp</code>）</h2>
    <p>架构门禁 Gate 3 规定全仓所有 <code>std::getenv()</code> 必须集中在 <code>engine/src/runtime_config.cpp</code>，启动时自动做跨节点一致性哈希检验：</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>分组</th><th>关键环境变量</th><th>默认值</th><th>调优作用</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>缓存与内存</strong></td>
            <td><code>SPARK_RADIX_CACHE_MB</code><br/><code>SPARK_ENGRAM_CACHE_MB</code><br/><code>SPARK_PREFILL_CHUNK</code></td>
            <td><code>2048</code><br/><code>512</code><br/><code>4096</code></td>
            <td>控制前缀树与 Engram Clock LRU 内存上限；长上下文吃紧时调小 <code>PREFILL_CHUNK</code>（如 1024）可压低 Scratch 峰值。</td>
          </tr>
          <tr>
            <td><strong>解码与投机</strong></td>
            <td><code>SPARK_OPTIMAL_STOP</code><br/><code>SPARK_COPY_DRAFTER</code><br/><code>SPARK_DISABLE_DECODE_GRAPH</code><br/><code>SPARK_DISABLE_PDL</code></td>
            <td><code>0</code><br/><code>0</code><br/><code>0</code><br/><code>0</code></td>
            <td>开启 <code>p_cum</code> 最优停步或无损后缀复制草稿；排障时可临时关闭 CUDA Graph 或 PDL 做 A/B 对比。</td>
          </tr>
          <tr>
            <td><strong>RDMA 与并发</strong></td>
            <td><code>SPARK_RDMA_FP32</code><br/><code>SPARK_RDMA_DUAL_KB</code><br/><code>SPARK_MAX_BATCH</code></td>
            <td><code>0</code> (BF16)<br/><code>32</code><br/><code>4</code></td>
            <td>精度排障切 FP32 AllReduce；调大/调小双轨条带化阈值；限制连续批处理最大活跃槽位数。</td>
          </tr>
          <tr>
            <td><strong>剖析与压测</strong></td>
            <td><code>SPARK_PROFILE</code><br/><code>SPARK_PROFILE_PREFILL</code><br/><code>SPARK_PREFILL_BENCH</code></td>
            <td><code>0</code><br/><code>0</code><br/><code>0</code></td>
            <td>逐子模块打印 <code>embed / engram / mhc / attn_qkv / moe_gate / moe_shared_rdma</code> 毫秒级耗时。</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h2 id="parity-and-gates">3. 数值对齐（Parity）与 7 条架构硬门禁</h2>
    <div class="code-card">
      <div class="code-header">
        <div class="code-file"><span class="code-lang">Shell</span> 日常开发与提交前必跑的四件套验证命令</div>
        <button class="copy-btn" data-copy>复制</button>
      </div>
      <pre><code># 1. 文档与 Skill 治理校验（0 Error / 0 Warning）
wing check --strict

# 2. 7 项架构硬门禁（DAG 无环、零 CUDA 污染、单入口 getenv、ABI 一致、禁 fast-math、Python 域隔离、CMake 7 层）
python3 scripts/arch_gate.py

# 3. C++/CUDA 算子单测 + 端到端 RadixCache/模型一致性测试（在 DGX Spark 硬件上运行）
ctest --test-dir engine/build --output-on-failure

# 4. 离线工具链（量化 / 去审查 / 官方 1214 数学对齐）Python 测试
pytest tools/tests -v</code></pre>
    </div>
    <p>
      想排查某个具体层或具体输入是否与官方 PyTorch <code>DeepSeek-V4.1-Flash-1214</code> 完全一致，可以直接用主程序的第 4 条命令：
      <code>spark-infer dump-logits --weights rank0.spkw --tokens 0,128,456 --out logits.bin</code>，把原始 FP32 logits 导出后与官方参考做余弦相似度与 Top-1/KL 对比。
    </p>
  `
});
