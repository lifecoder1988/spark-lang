window.SPARK_GUIDE_CHAPTERS.push({
  id: 'decoding',
  group: '推理引擎核心',
  order: 7,
  title: 'Decoding 解码与极速加速全解',
  shortTitle: 'Decoding 解码全链路',
  icon: '⚡',
  status: 'ready',
  readingTime: '16 分钟',
  keywords: ['decoding', 'decode', 'CUDA Graph', 'DSpark', 'Copy-Drafter', 'COPY_FIRST', 'Split-K', 'shared_stream', 'Continuous Batching', 'model_generate', 'model_batch', 'try_run_layer_segmented'],
  summary: '深度拆解 DGX Spark 带宽瓶颈下如何把 763B 模型解码推上 44–50 tok/s：分段 CUDA Graph、双流重叠共享专家、CSA2 Split-K、无损 Copy-Drafter、DSpark 投机解码与连续批处理。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 06</span>
      <span class="pill purple">内存带宽受限 (Memory-Bound)</span>
      <span class="pill green">3× Spark 实测 44–50.3 tok/s</span>
    </div>
    <h1>Decoding 解码全链路：突破 GB10 带宽墙的五重加速引擎</h1>
    <p class="lead">
      <strong>Decoding（自回归解码）</strong>每次只往前吐出 1 个（或投机验证 <code>1+k</code> 个）Token。
      在 DGX Spark 上，LPDDR5X 统一内存带宽远低于 HBM3e，每生成 1 步都要流过几十 GB 活跃权重，因此 Decode 是典型的 <strong>Memory-Bound + CPU Launch-Bound</strong> 战场。
      <code>spark-lang</code> 通过<strong>五重叠加优化</strong>硬生生把 763B 模型推到了 <strong>44–50.3 tok/s</strong>。
    </p>

    <div class="kpi-strip">
      <div class="kpi"><div class="kpi-val">2 Graph / 层</div><div class="kpi-label">EP_3X/TP3 折叠后每层仅 2 次图启动</div></div>
      <div class="kpi"><div class="kpi-val">Split-K = 16</div><div class="kpi-label">M≤2 解码注意力满载 SM 并行度</div></div>
      <div class="kpi"><div class="kpi-val">M = 1+k</div><div class="kpi-label">一次读权重同时验证 1+k 个 Token</div></div>
      <div class="kpi"><div class="kpi-val">0 ms 同步</div><div class="kpi-label">GPU Greedy + 零同步 MoE 派发</div></div>
    </div>

    <h2 id="prefill-vs-decode">1. 一张表看懂 Prefill vs Decoding 的本质差异</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>维度</th><th>Prefill（大 <code>M</code>，如 256–4096）</th><th>Decoding（小 <code>M</code>，<code>M=1</code> 或投机 <code>M=2..6</code>）</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>主要瓶颈</strong></td>
            <td>Tensor Core 算力 + L2 缓存命中 + Indexer 临时显存</td>
            <td><strong>LPDDR5X 内存读取带宽</strong> + Kernel 启动延迟 + RDMA 往返延迟</td>
          </tr>
          <tr>
            <td><strong>执行图机制</strong></td>
            <td>动态分块 eager 启动（每次 <code>seqlen</code> 变化）</td>
            <td><strong>分段 Per-Layer CUDA Graph</strong>（<code>try_run_layer_segmented</code>），把几十个小 Kernel 压成 2–3 次 <code>cudaGraphLaunch</code></td>
          </tr>
          <tr>
            <td><strong>MoE 算子</strong></td>
            <td>分组计数排序 + Tensor Core（<code>moe_prefill_tc.cu</code>）</td>
            <td><strong>零同步融合 GEMV</strong>（<code>launch_moe_decode_exl3_paired</code> / <code>launch_moe_decode_w13_swiglu_mxfp4</code> + <code>w2_reduce</code>）+ <code>shared_stream_</code> 并行重叠共享专家</td>
          </tr>
          <tr>
            <td><strong>CSA2 注意力</strong></td>
            <td>BF16 TC 稀疏注意力（<code>csa2_sparse_attn_prefill_tc_kernel</code>）</td>
            <td><strong>Split-K 并行归约</strong>（<code>M≤2</code> 用 <code>split_k=16</code>，<code>M≤4</code> 用 <code>8</code>，<code>M≤15</code> 用 <code>4</code>）防止单查询 SM 饥饿</td>
          </tr>
          <tr>
            <td><strong>Engram 预取</strong></td>
            <td>128 线程全开 + 行号排序打满随机 IOPS</td>
            <td><strong>48 线程快速池</strong>（<code>≤ 96 misses</code> 一波取完），且先查 L1 再查 L14，延迟完全藏在 Layer 0 计算背后</td>
          </tr>
          <tr>
            <td><strong>RDMA 通信</strong></td>
            <td><code>≥ 64 KiB</code> 双轨 50/50 条带化 + 分片 AllReduce</td>
            <td>小包低延迟直发，默认 <strong>BF16-wire AllReduce</strong>（带宽直接减半）+ 3-Spark 1-RTT 零转发三角归约</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h2 id="decode-loop">2. 单请求 Decode 主循环的三条路径（<code>model_generate.cpp:L253-L447</code>）</h2>
    <p>拿到 Prefill 产出的首个 <code>next_tok</code> 后，主循环每步优先尝试“白嫖”多 Token，按优先级分三条路径：</p>

    <div class="diagram-box">
      <div class="diagram-title">Decoding 每步决策树：Copy-Drafter → DSpark MTP → 标准 M=1 Decode</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">PATH 1 · 零算力草稿</div>
          <div class="step-title">COPY_FIRST 后缀复制</div>
          <div class="step-desc">在近 4096 Token 历史里搜 6–12 token 精确后缀匹配，命中直接抄后续词作草稿，<strong>直接省掉 ~6.7 ms DSpark 推理</strong>（适合代码改写/重复结构）。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">PATH 2 · 3 层 MTP 投机</div>
          <div class="step-title">DSpark + 自适应门控</div>
          <div class="step-desc"><code>run_dspark_draft_dev</code> 基于主干隐藏态生成至多 <code>dspark_block_size</code> 个草稿；由 EMA 接受率动态调节 <code>eff_conf_thresh</code>，低置信自动止步。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">VERIFY · 单次批验证</div>
          <div class="step-title">M = 1 + k 主模型前向</div>
          <div class="step-desc">把 <code>[next_tok, d₀..d_{k-1}]</code> 打包送进 <code>forward_internal</code>：用读 1 次权重的带宽，同时算出 <code>1+k</code> 个精确 logits，拒绝则回滚压缩 KV！</div>
        </div>
        <div class="flow-node">
          <div class="step-num">PATH 3 · 兜底单步</div>
          <div class="step-title">标准 M = 1 CUDA Graph</div>
          <div class="step-desc">受限解码、关闭投机或草稿为空时，走单 Token 分段 CUDA Graph 前向，并顺手把本步 <code>main_hidden</code> 播回 MTP 供下一步重新启用投机。</div>
        </div>
      </div>
    </div>

    <div class="code-card">
      <div class="code-header">
        <div class="code-file"><span class="code-lang">C++</span> engine/src/model/model_generate.cpp · L334-L422 (投机验证、KV 回滚与自适应门控)</div>
        <button class="copy-btn" data-copy>复制</button>
      </div>
      <pre><code>// 1. 验证前先保存压缩 KV 检查点（被拒草稿必须精确回滚，防止 comp_len 超前漂移）
auto comp_ckpts = save_compressor_checkpoints();
std::vector&lt;int32_t&gt; verify_in = { next_tok, drafts[0], ..., drafts[k-1] };
auto all_l = forward_internal(verify_in, cur_pos, /*all_logits=*/true, /*capture_main=*/true,
                              is_greedy ? &amp;greedy_ids : nullptr);

// 2. 逐位比对主模型结果与草稿；首个不匹配处产出纠正 token（bonus_tok）
int accepted = 0;
for (size_t i = 0; i &lt; drafts.size(); ++i) {
    if (verify_toks[i] == drafts[i]) { output.push_back(verify_toks[i]); ++accepted; }
    else { bonus_tok = verify_toks[i]; break; }
}
if (accepted &lt; (int)drafts.size()) {
    rollback_compressor_after_verify(comp_ckpts, cur_pos, 1 + accepted);
}

// 3. S8 自适应置信度控制器：根据 EMA 接受率动态松紧门槛
float step_acc = (float)accepted / (float)drafts.size();
ema_accept_rate = 0.70f * ema_accept_rate + 0.30f * step_acc;
if (ema_accept_rate &gt; 0.75f) eff_conf_thresh = std::max(0.15f, eff_conf_thresh - 0.05f);
else if (ema_accept_rate &lt; 0.35f) eff_conf_thresh = std::min(0.95f, eff_conf_thresh + 0.07f);

// 4. 一次性批量把 1+accepted 个已确认 token 播种进 MTP（避免重复读 78 MB main_proj！）
int advance = 1 + accepted;
run_dspark_prefill_seed_dev(main_hidden_dev_.as&lt;__nv_bfloat16&gt;(), old_cur_pos, advance);</code></pre>
    </div>

    <h2 id="segmented-cuda-graph">3. 单层极致压榨：分段 CUDA Graph 与双流重叠（<code>model_layers.cpp:L1040-L1323</code>）</h2>
    <p>
      每层 Transformer 里有 mHC Sinkhorn、RMSNorm、LoRA Q/KV、RoPE、FP8 量化、Router、Shared Experts、Routed MoE 等二三十个小 Kernel。
      在 Decode 阶段如果逐个由 CPU 发射，40 层就是上千次 Kernel Launch，CPU 开销直接吃掉数毫秒！
      但因为中间夹着动态 KV 长度的 CSA2 注意力和跨机 RDMA AllReduce，不能整层录成一张图。
      <code>try_run_layer_segmented()</code> 给出了极其漂亮的<strong>跨层折叠 + 分段图录制</strong>解法：
    </p>

    <div class="diagram-box">
      <div class="diagram-title">单层分段 CUDA Graph 流水（EP_3X / Native-TP3 模式下每层仅 2 次图启动！）</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">GRAPH A · seg_attn_pre</div>
          <div class="step-title">跨层折叠 + Q/KV 准备</div>
          <div class="step-desc"><strong>折叠上一层的 FFN <code>hc_post</code></strong> + 本层 Attn mHC + <code>wq_a/q_norm/wq_b</code> + RoPE + <code>wkv/kv_norm</code> + KV FP8 量化。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">EAGER · 动态长度</div>
          <div class="step-title">KV 更新 &amp; CSA2 Split-K</div>
          <div class="step-desc">写入滑窗/压缩 KV 并运行 CSA2 注意力（支持单流或 Continuous Batching 逐 Slot 切换）。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">GRAPH B · seg_ffn</div>
          <div class="step-title">输出投影 + 双流 MoE</div>
          <div class="step-desc">无 TP Attn 时把 <code>inv-RoPE + wo_a + wo_b</code> 折叠进本图！<code>shared_stream_</code> 并发算共享专家，主 Stream 跑路由 MoE 并在 <code>w2</code> 里直接融合相加！</div>
        </div>
        <div class="flow-node">
          <div class="step-num">RDMA · 延迟更新</div>
          <div class="step-title">BF16 AllReduce + 推迟</div>
          <div class="step-desc">执行 <code>all_reduce_sum_bf16</code>；若下一层无 Engram / 非 DSpark 目标层，直接把 <code>hc_post</code> <strong>推迟并折叠进下一层 Graph A</strong>！</div>
        </div>
      </div>
    </div>

    <ul>
      <li><strong>为什么第 1 次跑不录制，第 2 次才录制？</strong>（<code>L1060-L1091</code>）：<code>run_or_capture</code> 先用 1 步热身（<code>wvec[gidx] = 1</code>）完成所有延迟分配与静态初始化，第 2 步才 <code>cudaStreamBeginCapture(..., cudaStreamCaptureModeRelaxed)</code>，并配 RAII <code>CaptureAbortGuard</code> 保证异常安全。</li>
      <li><strong>双流重叠 + 零额外 Memset</strong>（<code>L1227-L1288</code>）：<code>x_norm</code> 一算完就通过 <code>ev_xnorm_ready_</code> 通知 <code>shared_stream_</code> 并行执行共享专家 <code>w1/w3/SwiGLU/w2</code>；主 Stream 同时跑 Router 和路由 MoE，最后在 <code>launch_moe_decode_w2_reduce_*</code> 里等待 <code>ev_shared_done_</code> 并把共享专家结果和 BF16 转换<strong>一次写回融合完成</strong>！</li>
    </ul>

    <h2 id="continuous-batching">4. 并发解码：Continuous Batching（<code>model_batch.cpp:L499-L775</code>）</h2>
    <p>多请求并发时，引擎执行<strong>迭代级连续批处理（Iteration-Level Continuous Batching）</strong>，让多个请求的 Decode 共享一次权重读取：</p>
    <ol>
      <li><strong>动态进出槽位</strong>（<code>L501-L583</code>）：每轮循环先把等待队列里的请求塞入空闲 KV Slot，做分块 Prefill；任何请求遇到 EOS 或满 <code>max_new_tokens</code> 立刻释放槽位。</li>
      <li><strong>并发感知草稿上限</strong>（<code>L591-L595</code>）：为保证确定性 <code>w2</code> 归约且不超 <code>M × topk ≤ 252</code>，随活跃并发数自动收紧草稿步数：<code>1 并发 → dspark_block_size</code>，<code>2 并发 → 4</code>，<code>3–4 并发 → 3</code>，<code>≥5 并发 → 2</code>；并用 <code>run_dspark_draft_batch_dev</code> <strong>只读 1 次 MTP 权重</strong>服务全部槽位！</li>
      <li><strong>共享矩阵乘 + 分槽注意力</strong>（<code>L645-L674</code> &amp; <code>model_layers.cpp:L1143-L1160</code>）：把所有活跃槽位的 <code>[next_tok, drafts...]</code> 拼成一个总 batch 送进 <code>forward_batch_tokens</code>——所有 Linear 与 MoE 全批共享权重，仅在 CSA2 KV 读写处用 <code>SlotSwapGuard</code> 逐槽切换 KV；当尾声只剩 1 个活跃槽位时自动切回分段 CUDA Graph 极速路径！</li>
      <li><strong>跨节点锁步采样</strong>（<code>L681-L700</code>）：非贪婪采样时由 Rank 0 统一采完所有槽位的候选 token，用<strong>单次 RDMA AllGather</strong> 同步给全部节点，防止多机分叉。</li>
    </ol>

    <div class="widget" id="decodingWidget">
      <div class="widget-head">
        <div class="widget-title">🧪 交互实验：Decoding 路径、Split-K 与投机加速模拟器</div>
        <span class="pill purple">对应 model_generate.cpp + model_batch.cpp + model_layers.cpp</span>
      </div>
      <div class="widget-controls">
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="decTopo">并行模式：</label>
          <select id="decTopo">
            <option value="ep3" selected>3× Spark (EP_3X / Native-TP3, !tp_attn)</option>
            <option value="tp2">2× Spark (TP_EP_2X, tp_attn)</option>
          </select>
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="decConc">活跃并发槽位：<strong id="decConcVal">1</strong></label>
          <input id="decConc" type="range" min="1" max="8" step="1" value="1" />
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="decSpec">投机解码：</label>
          <select id="decSpec">
            <option value="dspark" selected>DSpark MTP 开启</option>
            <option value="copy">Copy-Drafter 命中 (COPY_FIRST)</option>
            <option value="off">关闭投机 (标准 M=1)</option>
          </select>
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="decAcc">平均接受率：<strong id="decAccVal">65%</strong></label>
          <input id="decAcc" type="range" min="15" max="95" step="5" value="65" />
        </span>
      </div>
      <div class="widget-output" id="decodingWidgetOut"></div>
    </div>

    <div class="callout green">
      <div class="callout-title">✅ Decoding 核心源码速查清单</div>
      <ul>
        <li>单请求 Decode / Copy-Drafter / DSpark 循环：<code>engine/src/model/model_generate.cpp:L232-L476</code></li>
        <li>连续批处理 Decode 调度与槽位复用：<code>engine/src/model/model_batch.cpp:L499-L775</code></li>
        <li>分段 CUDA Graph 与双流共享专家重叠：<code>engine/src/model/model_layers.cpp:L1040-L1323</code></li>
        <li>DSpark 3 层 MTP Draft / Batch-Draft / Seed：<code>engine/src/model/model_dspark.cpp</code></li>
        <li>解码专属融合 MoE 算子：<code>engine/src/kernels/moe_decode_exl3.cu</code>、<code>engine/src/kernels/moe_mxfp4.cu</code></li>
        <li>CSA2 Split-K 解码注意力：<code>engine/src/kernels/csa2_attn.cu:L1419-L1470</code></li>
      </ul>
    </div>
  `
});
