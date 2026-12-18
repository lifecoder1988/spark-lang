window.SPARK_GUIDE_CHAPTERS.push({
  id: 'csa2-mhc',
  group: '推理引擎核心',
  order: 8,
  title: 'CSA2 稀疏注意力与 Single-Pass mHC',
  shortTitle: 'CSA2 注意力与 mHC',
  icon: '🔬',
  status: 'ready',
  readingTime: '15 分钟',
  keywords: ['CSA2', 'mHC', 'Hyper-Connections', 'Sinkhorn', 'Compressor', 'Indexer', 'kv_source', 'wo_a', 'attn_sink', 'FP4 KV', 'mhc_kernels', 'csa2_attn'],
  summary: '深度解析 DeepSeek-V4.1 独有的 40 层 CED 骨干：4-stream Single-Pass mHC（20 步 Sinkhorn 双随机混合）、CSA2 滑窗 128 + 两级 Indexer + 仅 4 层 kv_source 的 FP4 压缩 KV Cache。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 07</span>
      <span class="pill blue">DeepSeek-V4.1 核心模型架构</span>
      <span class="pill green">4-Stream mHC · 4/40 共享压缩 KV</span>
    </div>
    <h1>CSA2 稀疏注意力与 Single-Pass mHC 全解</h1>
    <p class="lead">
      读 <code>model_layers.cpp</code> 时最容易让人困惑的两个名词就是 <strong>mHC（Manifold-Constrained Hyper-Connections）</strong>
      和 <strong>CSA2（Compressed Sparse Attention v2）</strong>。它们不是普通 Transformer 的残差连接和 MHA，而是 DeepSeek-V4.1 用来同时拉高长程表达力、把 128K 长上下文 KV Cache 压到极致的杀手锏。
    </p>

    <div class="kpi-strip">
      <div class="kpi"><div class="kpi-val">hc_mult = 4</div><div class="kpi-label">4 条并行残差流（20 步 Sinkhorn 混合）</div></div>
      <div class="kpi"><div class="kpi-val">SW = 128</div><div class="kpi-label">每层精确局部滑动窗口（环形缓冲）</div></div>
      <div class="kpi"><div class="kpi-val">4 / 40 层</div><div class="kpi-label">仅 4 个 kv_source 层存储压缩 KV</div></div>
      <div class="kpi"><div class="kpi-val">~544 B/组</div><div class="kpi-label">压缩 KV (FP4+Scale) + Index K 极小占用</div></div>
    </div>

    <h2 id="mhc-architecture">1. Single-Pass mHC：从单残差流到 4 流双随机混合</h2>
    <p>
      传统 Transformer 只有 1 条维度为 <code>D=5120</code> 的残差流 <code>x ← x + Sublayer(RMSNorm(x))</code>。
      DeepSeek-V4.1 维护 <strong><code>hc_mult = 4</code> 条并行残差流</strong>（张量形状 <code>[seqlen, 4, 5120]</code>），每个子块（Attention 与 FFN）都执行三步：
    </p>
    <div class="diagram-box">
      <div class="diagram-title">单子块 Single-Pass mHC 数据流（engine/src/kernels/mhc_kernels.cu）</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">01 · 动态混合系数</div>
          <div class="step-title">hc_mixes_sinkhorn</div>
          <div class="step-desc">把 4 条流拼接成 <code>20480</code> 维投影出 <code>pre[4]</code>、<code>post[4]</code> 与 <code>comb[4×4]</code>，并对 <code>comb</code> 做 <strong>20 轮 Sinkhorn-Knopp</strong> 归一化为双随机矩阵（行和=列和=1）。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">02 · 塌缩入子层</div>
          <div class="step-title">hc_pre_rmsnorm</div>
          <div class="step-desc">按 <code>pre[4]</code> 加权合并 4 条流为单向量 <code>D=5120</code>，融合执行 <code>RMSNorm(eps=1e-20)</code> 得到 <code>x_norm</code> 送入 Attention 或 MoE。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">03 · 回写并混合 4 流</div>
          <div class="step-title">hc_post_update</div>
          <div class="step-desc">把子层输出 <code>sub_out</code> 按 <code>post[c]</code> 广播写回，并与 <code>comb @ h_stream</code> 的 4 流混合结果相加，更新下一态 <code>h_next</code>。</div>
        </div>
      </div>
    </div>

    <div class="formula-box">
      # mHC 核心数学（流形约束保证 40 层深度传播不梯度爆炸/幅度漂移）<br/>
      x_in       = ∑_{c=0..3} pre_c · h_c  →  x_norm = RMSNorm(x_in, eps=1e-20)<br/>
      H_comb     = Sinkhorn_20( exp(raw_comb) )     # Birkhoff 多面体双随机矩阵<br/>
      h'_c       = ∑_{j=0..3} H_comb[c, j] · h_j + post_c · Sublayer(x_norm)
      <span class="f-note">工程亮点（mhc_kernels.cu:L65-L180）：hc_mixes_proj_kernel 使用 kHcSplitK=8 确定性 Split-K 投影，零 cudaMemsetAsync、零 atomicAdd、100% 比特级确定；批处理/Prefill 走 hc_mixes_proj_batched_kernel，每 MAX_T 个 Token 只读一次 hc_fn，减少 8–16× DRAM 流量！而且在 Abliterate 篇中要求 wo_b 严格逐列保范，正是为了不破坏这里 Sinkhorn 动力学平衡。</span>
    </div>

    <h2 id="csa2-architecture">2. CSA2 稀疏注意力：滑窗 + 压缩器 + 两级 Indexer + 跨层共享</h2>
    <p>
      DeepSeek-V4.1 的 40 层按 <strong>CED（Compressor-Encoder-Decoder）</strong> 组织。每层注意力的 <code>head_dim = 512</code>，使用低秩 Query（<code>wq_a → q_norm → wq_b</code>）和 MQA 单头 Latent KV（<code>wkv → kv_norm</code>），并带<strong>尾段 YaRN RoPE 与输出逆 RoPE（<code>inv-RoPE</code>）</strong> + <strong>分组输出投影 <code>wo_a</code> → <code>wo_b</code></strong>。
    </p>
    <p>处理长上下文时，CSA2 把注意力 Key/Value 拆成<strong>近端精确 + 远端压缩稀疏</strong>两部分，并与可学习的 <code>attn_sink</code> 联合 Softmax 归约：</p>

    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>KV 组成部分</th><th>存储范围</th><th>格式与开销</th><th>源码定位</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>近端滑动窗口 KV</strong><br/>（<code>window_kv</code>）</td>
            <td>每层独立，保留最近 <code>win = 128</code> 个 token（环形缓冲额外留 <code>+32</code> 余量防 Verify 覆盖活历史）</td>
            <td>FP8 量化对齐后的 BF16 <code>[win_cap, 512]</code>，每层仅 ~160 KiB</td>
            <td><code>model_layers.cpp:L100-L130</code></td>
          </tr>
          <tr>
            <td><strong>远端压缩 KV</strong><br/>（<code>comp_kv_fp4</code>）</td>
            <td><strong>40 层中仅 4 个 <code>kv_source</code> 层计算并存储</strong>，其后多层直接复用该 <code>active_kv_source_layer_</code>！</td>
            <td>每 <code>ratio=2</code> 个 token 经 <code>compressor.wkv + wgate</code> 做 Softmax 池化后压成 <strong>FP4 E2M1 + UE8M0</strong>（约 288 B/组）</td>
            <td><code>model_layers.cpp:L143-L230</code><br/><code>csa2_attn.cu:L1475-L1550</code></td>
          </tr>
          <tr>
            <td><strong>两级稀疏 Indexer</strong><br/>（<code>index_k</code>）</td>
            <td>随 <code>kv_source</code> 层存储，每压缩组 128 维索引键（256 B/组）</td>
            <td>用 <code>csa2_indexer_scores_tc_kernel</code>（ReLU 加权点积）算出每组相关性得分，全 GPU 选出 Top-K 远端块（零 D2H 同步）</td>
            <td><code>csa2_attn.cu:L1240-L1415</code></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="code-card">
      <div class="code-header">
        <div class="code-file"><span class="code-lang">C++</span> engine/src/model/model_layers.cpp · L156-L165 (零同步 Ratio=2 Compressor 池化)</div>
        <button class="copy-btn" data-copy>复制</button>
      </div>
      <pre><code>} else if (ratio == 2 &amp;&amp; kc.comp_kv_ring_dev.bytes() &gt; 0) {
    // 8 槽 GPU 环形缓冲实现零 Host 同步 ratio=2 Softmax 池化（Decode / Verify / Prefill 全覆盖！）
    auto* raw_kv = scratch_.alloc&lt;float&gt;(static_cast&lt;size_t&gt;(seqlen) * cfg_.head_dim);
    auto* raw_sc = scratch_.alloc&lt;float&gt;(static_cast&lt;size_t&gt;(seqlen) * cfg_.head_dim);
    kernels::launch_linear_f32_out(x_norm, *comp_wkv, raw_kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
    kernels::launch_linear_f32_out(x_norm, weights_-&gt;get(pfx + "compressor.wgate.weight"), raw_sc, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
    kernels::launch_compressor_pool_r2(
        raw_kv, raw_sc, kc.comp_kv_ring_dev.as&lt;float&gt;(), kc.comp_score_ring_dev.as&lt;float&gt;(),
        comp_lat, seqlen, start_pos, cfg_.head_dim, stream_);
    new_groups = ((start_pos + seqlen) / 2) - (start_pos / 2);
}</code></pre>
    </div>

    <div class="widget" id="csa2Widget">
      <div class="widget-head">
        <div class="widget-title">🧪 交互实验：CSA2 压缩稀疏 KV 显存节省 &amp; 注意力覆盖计算器</div>
        <span class="pill blue">对比传统 MHA BF16 KV vs DeepSeek-V4.1 CSA2</span>
      </div>
      <div class="widget-controls">
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="csa2Ctx">上下文长度：<strong id="csa2CtxVal">32768</strong> tok</label>
          <input id="csa2Ctx" type="range" min="512" max="131072" step="512" value="32768" />
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="csa2Topk">远端压缩 Top-K：</label>
          <select id="csa2Topk">
            <option value="256">256 组 (覆盖 512 远端 tok)</option>
            <option value="512" selected>512 组 (覆盖 1024 远端 tok)</option>
            <option value="1024">1024 组 (覆盖 2048 远端 tok)</option>
          </select>
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="csa2Slots">并发 KV 槽位数：<strong id="csa2SlotsVal">1</strong></label>
          <input id="csa2Slots" type="range" min="1" max="8" step="1" value="1" />
        </span>
      </div>
      <div class="widget-output" id="csa2WidgetOut"></div>
    </div>

    <div class="callout green">
      <div class="callout-title">✅ 关键源码坐标</div>
      <ul>
        <li>mHC 投影 / 20-iter Sinkhorn / 融合 <code>hc_pre_rmsnorm</code> / <code>hc_post</code>：<code>engine/src/kernels/mhc_kernels.cu</code></li>
        <li>CSA2 压缩池化、Indexer TC、Prefill TC &amp; Split-K 注意力：<code>engine/src/kernels/csa2_attn.cu</code></li>
        <li>分组输出投影 <code>wo_a</code>：<code>engine/src/kernels/grouped_wo_a.cu</code></li>
        <li><code>kv_source</code> 共享与 <code>window_kv</code> 环形管理：<code>engine/src/model/model_layers.cpp:L70-L360</code></li>
      </ul>
    </div>
  `
});
