window.SPARK_GUIDE_CHAPTERS.push({
  id: 'prefill',
  group: '推理引擎核心',
  order: 6,
  title: 'Prefill 预填充全链路精读',
  shortTitle: 'Prefill 预填充全链路',
  icon: '🚀',
  status: 'ready',
  readingTime: '15 分钟',
  keywords: ['prefill', 'TTFT', 'Chunked Prefill', 'RadixPrefixCache', 'moe_prefill_tc', 'launch_moe_prefill_exl3_fp8_tc', 'launch_moe_prefill_mxfp4_tc', 'csa2_sparse_attn_prefill_tc_kernel', 'compressor_pool_r2_prefill_kernel', 'model_generate'],
  summary: '从 RadixPrefixCache 前缀复用到动态 128 MiB 索引分块，再到 EXL3/MXFP4 Tensor Core 分组 MoE、CSA2 稀疏预填充与 128 线程 NVMe Engram，完整拆解 Prefill 全链路。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 05</span>
      <span class="pill blue">计算 + L2 复用密集型</span>
      <span class="pill green">TTFT 极速优化 · Tensor Core 全开</span>
    </div>
    <h1>Prefill 预填充全链路：调度、分块与 Tensor Core 算子</h1>
    <p class="lead">
      <strong>Prefill（预填充）</strong>负责把用户输入的整段 Prompt 一次性（或分块）前向算完，填满 40 层的 KV Cache 并吐出第 1 个生成 Token（决定 <strong>TTFT 首字延迟</strong>）。
      与单 Token 解码（严格受限于 LPDDR5X 显存带宽）不同，Prefill 一次处理成百上千个 Token（大 <code>M</code>），核心哲学是：<strong>尽量跳过重复计算（RadixCache）、权重只从主存读一次（L2/片上复用）、把 GB10 <code>sm_121a</code> 的 FP8/BF16 Tensor Core 吃满</strong>。
    </p>

    <div class="kpi-strip">
      <div class="kpi"><div class="kpi-val">≤ 128 MiB</div><div class="kpi-label">单块 Indexer 评分矩阵硬上限</div></div>
      <div class="kpi"><div class="kpi-val">M ≥ 96 / 192</div><div class="kpi-label">MXFP4 / EXL3 分组 TC MoE 触发线</div></div>
      <div class="kpi"><div class="kpi-val">128 线程</div><div class="kpi-label">Engram 大批量 NVMe 并发池</div></div>
      <div class="kpi"><div class="kpi-val">10–50×</div><div class="kpi-label">RadixPrefixCache 多轮 TTFT 加速</div></div>
    </div>

    <h2 id="prefill-pipeline">1. 一条请求在 Prefill 阶段走过哪 6 步？</h2>
    <div class="diagram-box">
      <div class="diagram-title">单请求 Prefill 完整生命周期（engine/src/model/model_generate.cpp:L87-L212）</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">STEP 01 · 前缀命中</div>
          <div class="step-title">RadixPrefixCache</div>
          <div class="step-desc">按 <code>block_tokens=4</code> 对齐查基数树，多机 AllGather 确认一致 <code>matched_len</code> 后直接恢复 KV + MTP 快照。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">STEP 02 · 检查点切分</div>
          <div class="step-title">seg_ends 规划</div>
          <div class="step-desc">把未命中后缀按 <code>prefix_hint_len</code>（系统提示词）和块对齐边界拆段，段末顺手插回 RadixCache。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">STEP 03 · 动态防爆分块</div>
          <div class="step-title">cur_chunk 自适应</div>
          <div class="step-desc">从 <code>max_prefill_chunk</code> 起步，若 <code>cur_chunk × (pos + cur_chunk) × 4B &gt; 128 MiB</code> 则折半（底线 256）。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">STEP 04 · 40 层大 M 前向</div>
          <div class="step-title">forward_internal</div>
          <div class="step-desc">激活 Engram 128 线程预取 + 并行压缩池化 + CSA2 TC 稀疏注意力 + 分组 TC MoE + 双轨 RDMA。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">STEP 05 · DSpark 播种</div>
          <div class="step-title">run_dspark_prefill_seed</div>
          <div class="step-desc">仅取尾部滑窗行注入 3 层 MTP KV Cache，拷贝末 Token <code>last_mh_dev_</code>，省下 16× 冗余计算。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">STEP 06 · 首字产出</div>
          <div class="step-title">select_next_token</div>
          <div class="step-desc">仅在最后一块计算 GPU Greedy/采样并广播，记录 <code>prefill_ms</code>，重置 Profiler 后转入 Decode。</div>
        </div>
      </div>
    </div>

    <h2 id="radix-and-chunking">2. 前缀复用（RadixCache）与动态分块源码精读</h2>
    <p>
      为什么在 <code>model_generate.cpp:L87-L92</code> 要<strong>先设好 <code>expert_topp</code> 再查 RadixCache</strong>？
      注释里点明了原因：防止上一次开过有损 <code>expert_topp &lt; 1.0</code> 的请求污染本次无损 Prefill，或者把有损 KV 快照写进前缀树“投毒”。
      只有同时满足 <code>!has_images &amp;&amp; lossless_moe</code> 时才启用 RadixCache。
    </p>
    <p>
      块对齐（<code>block_tokens = 4</code>，即 <code>lcm(compress_ratios)</code>）则是 DeepSeek-V4.1 的关键约束（见 <code>engine/include/spark/radix_cache.hpp:L12-L30</code>）：
      只有在 <code>compress_ratio</code> 最小公倍数边界处，CSA2 压缩器的局部残余缓冲才是空的，恢复快照才能做到 <strong>100% 比特级无损一致</strong>，而且 40 层里只有 4 个 <code>kv_source</code> 层需要存压缩 KV + Index K，显存/内存开销极低。
    </p>

    <div class="code-card">
      <div class="code-header">
        <div class="code-file"><span class="code-lang">C++</span> engine/src/model/model_generate.cpp · L158-L203 (动态 Chunked Prefill 主循环)</div>
        <button class="copy-btn" data-copy>复制</button>
      </div>
      <pre><code>int prefill_pos = matched_len;
const int max_prefill_chunk = std::min(max_prefill_chunk_, cfg_.runtime_max_seq_len);
for (int seg_end : seg_ends) {
    if (seg_end &lt;= prefill_pos) continue;
    while (prefill_pos &lt; seg_end) {
        // 保证 CSA2 Indexer 评分矩阵 idx_sc = cur_chunk * comp_len * 4B 永远 &lt;= 128 MiB！
        int cur_chunk = max_prefill_chunk;
        while (cur_chunk &gt; 256) {
            int est_comp = prefill_pos + cur_chunk;
            if ((uint64_t)cur_chunk * (uint64_t)est_comp * 4ULL &lt;= (128ULL * 1024 * 1024)) break;
            cur_chunk /= 2;
        }
        int step_end = std::min(seg_end, prefill_pos + cur_chunk);
        std::vector&lt;int32_t&gt; chunk(prompt_tokens.begin() + prefill_pos, prompt_tokens.begin() + step_end);
        bool is_last_chunk = (step_end == prompt_len);

        logits = forward_internal(chunk, prefill_pos, /*all_logits=*/false, use_spec,
                                  (use_gpu_greedy &amp;&amp; is_last_chunk) ? &amp;greedy_ids : nullptr,
                                  has_images ? images : nullptr);
        if (use_spec &amp;&amp; mh_stride &gt; 0) {
            // 为 DSpark 投机头填充末尾滑动窗口 KV（只算尾部窗口，长 prompt 省 16x 计算）
            run_dspark_prefill_seed_dev(main_hidden_dev_.as&lt;__nv_bfloat16&gt;(), prefill_pos, (int)chunk.size());
        }
        prefill_pos = step_end;
    }
    // 到达块对齐检查点时，把最新 KV 快照写入 RadixPrefixCache 供后续多轮复用
    if (use_radix &amp;&amp; prefill_pos &gt; matched_len &amp;&amp; (prefill_pos % block_toks == 0)) {
        radix_cache_-&gt;insert_prefix(prompt_tokens, capture_kv_snapshot(prefill_pos, ...));
    }
}</code></pre>
    </div>

    <div class="callout amber">
      <div class="callout-title">📌 单请求 vs 连续批处理（Continuous Batching）的 Prefill 差异</div>
      <ul>
        <li><strong>单请求（<code>model_generate.cpp:L160</code>）</strong>：受 <code>SPARK_PREFILL_CHUNK</code> 控制（默认 <code>4096</code>，单节点/全头副本下在 <code>model_init.cpp:L267</code> 封顶 <code>2048</code>），按 128 MiB Indexer 缓冲公式自适应收缩。</li>
        <li><strong>连续批处理（<code>model_batch.cpp:L471, L543-L558</code>）</strong>：接纳新请求进入空闲 KV Slot 时通过 <code>SlotSwapGuard</code> 切入该槽位的 KV，按上限 <code>512</code> 的小块循环 prefill，避免单个超长 Prompt 长时间阻塞正在并发 Decode 的其他请求。</li>
      </ul>
    </div>

    <h2 id="prefill-kernels">3. Prefill 专属四大加速内核（为什么比 Decode 吞吐高几十倍？）</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>模块</th><th>Prefill 触发条件 &amp; 内核</th><th>核心优化原理</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>EXL3 分组 MoE</strong><br/>（2× Spark）</td>
            <td><code>seqlen ≥ 192</code>（<code>SPARK_EXL3_TC_PREFILL_MIN_M</code>）<br/><code>moe_prefill_tc.cu:L803</code><br/><code>launch_moe_prefill_exl3_fp8_tc</code></td>
            <td>零同步 GPU 计数排序把同专家 Token 聚成 Tile；<strong>片上即时把 EXL3 Trellis 解码成 FP8 E4M3</strong>，直接喂给 Blackwell <code>sm_121a</code> <code>m16n8k32</code> Tensor Core（<code>kind::mxf8f6f4</code>），<strong>0 字节全局反量化写回</strong>，每个活跃专家权重只从 DRAM 读 1 次！</td>
          </tr>
          <tr>
            <td><strong>MXFP4 分组 MoE</strong><br/>（3× Spark）</td>
            <td><code>seqlen ≥ 96</code><br/><code>moe_prefill_tc.cu:L1443</code><br/><code>launch_moe_prefill_mxfp4_tc</code></td>
            <td>结合 <strong>PDL（Programmatic Dependent Launch）</strong> 流水重叠启动 <code>w13_swiglu</code> 与 <code>w2</code> 分组 TC 算子；且在 <code>model_layers.cpp:L637</code> 趁 <code>x_norm</code> 还热在 L2 里先算 <code>shared_experts</code> 直接覆盖 <code>y_acc_f32</code>，省掉 40–80 MiB <code>cudaMemsetAsync</code>！</td>
          </tr>
          <tr>
            <td><strong>CSA2 稀疏注意力 &amp; Indexer</strong></td>
            <td><code>seqlen ≥ 16 &amp;&amp; total_topk ≥ 16</code><br/><code>csa2_attn.cu:L1006 / L1327 / L1475</code></td>
            <td>① <code>compressor_pool_r2_prefill_kernel</code> 并行做 ratio=2 Softmax 池化并顺带回填 Decode 环形缓冲；<br/>② <code>csa2_indexer_scores_tc_kernel</code> 用 BF16 TC 一次加载 64 行 K 供所有头复用（比标量快 20×+）；<br/>③ <code>csa2_sparse_attn_prefill_tc_kernel</code>（<code>BH=32, BKV=32, D=512</code>）跑满 BF16 TC 稀疏注意力。</td>
          </tr>
          <tr>
            <td><strong>Dense 投影 / Engram / RDMA</strong></td>
            <td><code>tc_gemm.cu:L313</code> / <code>grouped_wo_a.cu:L148</code> / <code>mhc_kernels.cu:L156</code> / <code>engram.cpp:L381</code> / <code>rdma_comm.cpp:L242</code></td>
            <td>Dense 线性层自动切 <code>M &gt; 16</code> MXFP8 TC GEMM；mHC 切 Tiled 读法减 8–16× 带宽；Engram 唤醒全部 <strong>128 线程</strong>按行号排序打满 NVMe IOPS；RDMA 对 <code>≥ 64 KiB</code> 大包启用双口 ConnectX-7 <strong>50/50 双轨条带化</strong>，且 AllReduce 分片 ≤ 64/160 行不爆 8 MiB staging 区。</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="code-card">
      <div class="code-header">
        <div class="code-file"><span class="code-lang">C++</span> engine/src/model/model_layers.cpp · L593-L676 (MoE 四档路径决策)</div>
        <button class="copy-btn" data-copy>复制</button>
      </div>
      <pre><code>// 根据权重格式（MXFP4 vs 均匀 EXL3）和 seqlen 自动选择最优 MoE 路径：
const bool use_tc_prefill       = (!is_mtp &amp;&amp; seqlen &gt;= rcfg.exl3_tc_prefill_min_m &amp;&amp; is_uniform_exl3 &amp;&amp; ...);
const bool use_mxfp4_tc_prefill = (!is_mtp &amp;&amp; seqlen &gt;= 96 &amp;&amp; is_pure_mxfp4 &amp;&amp; ...);
const bool any_tc_prefill       = (use_tc_prefill || use_mxfp4_tc_prefill);
const bool use_l2_dequant_prefill = (!any_tc_prefill &amp;&amp; seqlen &gt;= rcfg.exl3_dequant_min_m &amp;&amp; is_uniform_exl3 &amp;&amp; ...);
const bool use_fused_moe        = (!any_tc_prefill &amp;&amp; !use_l2_dequant_prefill &amp;&amp; fused_act_bytes &lt;= 32 MiB);

// 优先级：MXFP4 TC Prefill (M&gt;=96) &gt; EXL3→FP8 TC Prefill (M&gt;=192) &gt; Fused Decode/Short-Prefill &gt; L2 Dequant
if (use_mxfp4_tc_prefill) {
    tc_prefill_done = kernels::launch_moe_prefill_mxfp4_tc(...);
} else if (use_tc_prefill) {
    tc_prefill_done = kernels::launch_moe_prefill_exl3_fp8_tc(...);
}</code></pre>
    </div>

    <div class="widget" id="prefillWidget">
      <div class="widget-head">
        <div class="widget-title">🧪 交互实验：Prefill 分块与全栈算子路由模拟器</div>
        <span class="pill blue">对应 model_generate.cpp + model_layers.cpp</span>
      </div>
      <div class="widget-controls">
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="pfTopo">集群拓扑：</label>
          <select id="pfTopo">
            <option value="exl3-2x" selected>2× Spark (EXL3 2.75 bpw)</option>
            <option value="mxfp4-3x">3× Spark (原生 MXFP4)</option>
          </select>
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="pfPromptLen">Prompt 长度：<strong id="pfPromptLenVal">8192</strong> tok</label>
          <input id="pfPromptLen" type="range" min="16" max="32768" step="64" value="8192" />
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="pfMatched">Radix 命中前缀：<strong id="pfMatchedVal">0</strong> tok</label>
          <input id="pfMatched" type="range" min="0" max="16384" step="64" value="0" />
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="pfMaxChunk">SPARK_PREFILL_CHUNK：</label>
          <select id="pfMaxChunk">
            <option value="512">512</option>
            <option value="1024">1024</option>
            <option value="2048" selected>2048</option>
            <option value="4096">4096</option>
          </select>
        </span>
      </div>
      <div class="widget-output" id="prefillWidgetOut"></div>
    </div>

    <h2 id="prefill-tuning">4. 常用 Prefill 环境变量与性能剖析</h2>
    <ul>
      <li><code>SPARK_PREFILL_CHUNK</code>（默认 <code>4096</code>，范围 <code>[64, 4096]</code>）：控制最大 Prefill 块大小，调小可降低峰值显存与连续批处理队头延迟。</li>
      <li><code>SPARK_EXL3_TC_PREFILL_MIN_M</code>（默认 <code>192</code>）：控制 2× Spark 何时切入 EXL3→FP8 Tensor Core 分组 MoE。</li>
      <li><code>SPARK_PROFILE=1 SPARK_PROFILE_PREFILL=1</code>：专门打印 Prefill 阶段各子模块耗时（<code>model_generate.cpp:L207</code>），之后自动清零计数器以免污染 Decode 剖析。</li>
      <li><code>SPARK_PREFILL_BENCH=1 SPARK_PREFILL_MAX_LEN=8192</code>：驱动 <code>engine/src/bench_runner.cpp:L146</code> 做多长度端到端 Prefill 吞吐扫测。</li>
    </ul>
  `
});
