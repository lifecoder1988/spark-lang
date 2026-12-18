window.SPARK_GUIDE_CHAPTERS.push({
  id: 'dspark',
  group: '推理引擎核心',
  order: 10,
  title: 'DSpark 3 层 MTP 内部架构深潜',
  shortTitle: 'DSpark MTP 架构深潜',
  icon: '🎯',
  status: 'ready',
  readingTime: '12 分钟',
  keywords: ['DSpark', 'MTP', 'main_proj', 'noise_token', 'markov_head', 'confidence_head', 'p_cum', 'optimal_stop', 'model_dspark'],
  summary: '深入 model_dspark.cpp 内部：4 目标层 hc_mean 捕获、noise_token 并发块预测、3 层 128-专家 MTP、Markov 局部转移偏置与 confidence_head 最优停步数学公式。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 09</span>
      <span class="pill purple">DeepSeek 3-Layer MTP (13.59B)</span>
      <span class="pill green">12B 融合 RDMA · 最优停步控制</span>
    </div>
    <h1>DSpark 3 层 MTP 内部架构深潜</h1>
    <p class="lead">
      在 Decoding 篇我们已经看清了外部的“草稿 → 批验证 → 压缩 KV 回滚”闭环。这一章直接钻进 <code>engine/src/model/model_dspark.cpp</code>，
      看清 <strong>DSpark 是如何一次前向并行猜出 <code>B</code> 个草稿 Token、为什么它比传统自回归小模型快得多，以及 <code>confidence_head</code> 的数学停步准则</strong>。
    </p>

    <h2 id="dspark-internals">1. DSpark 的 4 步内部流水线（<code>model_dspark.cpp:L11-L386</code>）</h2>
    <div class="diagram-box">
      <div class="diagram-title">从主干特征捕获到草稿 Token 产出（100% GPU 常驻零冗余读）</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">01 · 主干多深度捕态</div>
          <div class="step-title">hc_mean_capture + Seed</div>
          <div class="step-desc">主干跑过 4 个目标层时在 GPU 上直接取 4-stream 均值拼成 <code>mh_dev</code>；Seed 时仅取尾部 <code>win=128</code> 行过 <code>mtp.0.main_proj</code> 写入 3 层 <code>mtp_window_kv_</code>（省 16× 计算）。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">02 · 1 Real + (B-1) Noise</div>
          <div class="step-title">块式输入构造</div>
          <div class="step-desc">构造长度 <code>B</code> 的输入块 <code>[last_tok, NOISE, NOISE, ...]</code>；<code>noise_emb_dev_</code> 永久缓存只算 1 次，所以每步仅查 1 个真实 token 的 Embedding + AllReduce！</div>
        </div>
        <div class="flow-node">
          <div class="step-num">03 · 3 层轻量 MTP 块</div>
          <div class="step-title">mtp.0 .. mtp.2 (128 专家)</div>
          <div class="step-desc">每层拥有独立 mHC、滑窗+草稿拼接注意力（<code>win + B</code>）和 <strong>128 专家 MXFP4 MoE</strong>，一次前向直接输出全部 <code>B</code> 个未来位置的隐藏状态！</div>
        </div>
        <div class="flow-node">
          <div class="step-num">04 · Markov + 置信门控</div>
          <div class="step-title">串行自回归精修 + 停步</div>
          <div class="step-desc">先用共享 <code>head.weight</code> 一次算出 <code>B</code> 份基础 logits；再逐位加 <code>markov_head</code> 局部转移偏置、算 <code>confidence_head</code> 接受概率，并把 Argmax + <code>clogit</code> 打包成 <strong>12 字节单次 RDMA AllGather</strong>！</div>
        </div>
      </div>
    </div>

    <div class="callout amber">
      <div class="callout-title">🔥 为什么 DSpark 比传统“小模型串行猜 5 次”快这么多？</div>
      传统投机解码需要让草稿模型串行跑 5 次前向（读 5 次草稿权重）。
      而 DeepSeek-V4.1 的 DSpark 用 <code>[last_tok, NOISE, ..., NOISE]</code> 把 <code>B</code> 个预测位置打包成<strong>单次 <code>M=B</code> 并行前向</strong>，3 层 MTP 权重只读 <strong>1 次</strong>！
      仅在最后极轻量的 <code>markov_head</code>（低秩 <code>dspark_markov_rank</code>）和 <code>confidence_head</code>（1 个点积）上按位串行修正依赖关系，整个 Draft 阶段仅耗数毫秒。
    </div>

    <h2 id="optimal-stopping">2. 两种草稿停步策略：固定/EMA 阈值 vs 最优期望吞吐停步（<code>p_cum</code>）</h2>
    <p>
      草稿猜太长会把无效 Token 塞进主模型白耗验证时间，猜太短又浪费带宽红利。
      查看 <code>model_dspark.cpp:L312-L384</code>，引擎内置了两套停步算法：
    </p>
    <div class="formula-box">
      # 每步置信概率（严格保持 BF16→FP32 原生精度，严禁量化或修改 mtp.2.confidence_head.proj！）<br/>
      p_i    = sigmoid( confidence_head( [ x_col[i] ; markov_embed(prev_id) ] ) )<br/>
      p_cum  = ∏_{j=0..i} p_j<br/><br/>
      # 模式 A（默认）：自适应门控（conf_threshold ≥ 0）<br/>
      若 p_i &lt; eff_conf_thresh  ⇒  立即停止起草（外部用 EMA 接受率闭环调 eff_conf_thresh）<br/><br/>
      # 模式 B（SPARK_OPTIMAL_STOP=1 或 conf_threshold &lt; 0）：边际吞吐最优停步<br/>
      继续增加第 i 个草稿的边际收益为 p_cum 个期望 token，边际耗时为 Δt_moe (≈ 7.5 ms)；<br/>
      当且仅当新吞吐高于当前吞吐时继续：  (exp_toks + p_cum) / (step_ms + Δt_moe) ≥ exp_toks / step_ms<br/>
      化简即代码第 376 行判据：  <strong>p_cum ≥ (Δt_moe · exp_toks) / step_ms</strong>
      <span class="f-note">这条不等式极其优雅：当前面草稿已经攒了很高的期望产出（exp_toks 大）时，对后续草稿的要求自动变严格；反之若当前步基础开销（step_ms ≈ 36 ms）占比高，则会适当多猜一步把带宽摊薄！</span>
    </div>

    <div class="code-card">
      <div class="code-header">
        <div class="code-file"><span class="code-lang">C++</span> engine/src/model/model_dspark.cpp · L353-L383 (12B 融合 Argmax+Conf RDMA 与最优停步)</div>
        <button class="copy-btn" data-copy>复制</button>
      </div>
      <pre><code>if (comm_-&gt;world_size() &gt; 1 &amp;&amp; (local_v &lt; cfg_.vocab_size || has_conf)) {
    // 把局部最大 logit、对应 token id 和置信度 clogit 塞进 12 字节结构体一次 RDMA 同步！
    struct DraftArgConf { float val; int32_t idx; float clogit; };
    DraftArgConf my_ac{local_val, tok, clogit};
    std::vector&lt;DraftArgConf&gt; all_ac(comm_-&gt;world_size());
    comm_-&gt;all_gather_bytes_host(&amp;my_ac, all_ac.data(), sizeof(DraftArgConf));
    // ... 选全局最大 logit 的 token（同分取小 id 保证跨机确定性）
}
float conf_prob = has_conf ? (1.0f / (1.0f + std::exp(-clogit))) : 1.0f;
if (use_opt_stop) {
    p_cum *= conf_prob;
    if (p_cum &lt; (kDtMoe * exp_toks / step_ms)) break;  // 边际吞吐不再上升 -> 最优停步！
    exp_toks += p_cum;
    step_ms += kDtMoe;
} else {
    if (conf_prob &lt; conf_threshold) break;
}
drafted.push_back(tok);
prev_id = tok;</code></pre>
    </div>

    <div class="widget" id="dsparkWidget">
      <div class="widget-head">
        <div class="widget-title">🧪 交互实验：DSpark 边际最优停步（p_cum）vs 固定阈值模拟器</div>
        <span class="pill purple">对应 model_dspark.cpp:L372-L384</span>
      </div>
      <div class="widget-controls">
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="dsProbs">5 步预测置信度（逗号分隔）：</label>
          <input id="dsProbs" type="text" value="0.92, 0.85, 0.72, 0.58, 0.40" style="min-width:230px;" />
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="dsThresh">固定阈值：<strong id="dsThreshVal">0.60</strong></label>
          <input id="dsThresh" type="range" min="0.20" max="0.95" step="0.05" value="0.60" />
        </span>
        <button class="btn primary" id="dsRunBtn">对比停步决策</button>
      </div>
      <div class="widget-output" id="dsparkWidgetOut"></div>
    </div>
  `
});
