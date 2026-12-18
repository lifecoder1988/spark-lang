window.SPARK_GUIDE_CHAPTERS.push({
  id: 'engram',
  group: '离线工具与存储底座',
  order: 2,
  title: 'Engram 条件记忆全解',
  shortTitle: 'Engram 原理与代码',
  icon: '🧠',
  status: 'ready',
  readingTime: '14 分钟',
  keywords: ['engram', '条件记忆', 'Richard Semon', 'DeepSeek', 'N-gram', 'O_DIRECT', 'Clock LRU', 'spke', 'SPKM0001', 'engram_gate_inject'],
  summary: '系统回答 Engram 是什么、谁发明了 Engram、它如何通过 O(1) N-gram 查表与 NVMe 异步预取在 DeepSeek-V4.1 中工作，并逐行拆解源码。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 01</span>
      <span class="pill blue">条件记忆 (Conditional Memory)</span>
      <span class="pill green">NVMe 189.12 GiB 零显存驻留</span>
    </div>
    <h1>Engram：什么是 Engram、谁发明的、如何工作</h1>
    <p class="lead">
      在 <code>DeepSeek-V4.1-Flash-1214</code> 中，Engram 是一张位于第 1 层与第 14 层的超大静态 N-gram 查表记忆（总计 <strong>189.12 GiB</strong>）。
      本节先回答“概念与发明者”，再把 <code>spark-lang</code> 中离线拆表、滚动哈希、NVMe 异步预取与 GPU 门控注入的完整代码串起来讲透。
    </p>

    <h2 id="what-is-engram">1. Engram 是什么意思？</h2>
    <div class="card-grid">
      <div class="card">
        <div class="card-kicker">神经科学本义（词源）</div>
        <div class="card-title">记忆痕迹（Memory Trace）</div>
        <p class="card-desc">
          英语 <strong>engram</strong> 源自希腊语 <em>en-</em>（内部）+ <em>-gramma</em>（刻痕/书写），指大脑中因学习与经历而留下的<strong>物理性神经印记</strong>——当线索再次出现时，可以直接激活整段记忆，而不必从头推理一遍。
        </p>
      </div>
      <div class="card">
        <div class="card-kicker">大语言模型中的含义</div>
        <div class="card-title">可扩展查表的「条件记忆」</div>
        <p class="card-desc">
          MoE 解决的是<strong>条件计算（Conditional Computation）</strong>，而 Engram 开辟了另一条稀疏轴：<strong>条件记忆（Conditional Memory）</strong>。
          它把海量静态语言片段、实体名、固定搭配存进超大外部 Embedding 表，推理时根据局部 N-gram 以 <strong>O(1) 哈希查表</strong>直接取回，释放 Transformer 主干算力去专心做长程推理。
        </p>
      </div>
    </div>

    <div class="callout amber">
      <div class="callout-title">💡 直觉理解：为什么 Transformer 需要 Engram？</div>
      传统 Transformer 哪怕只是看到 <code>"Alexander the Great"</code> 或 <code>"NVIDIA GB10"</code> 这样的固定短语，也得在浅层用多层 Attention + FFN 反复把几个 token 拼成语义概念，这相当于<strong>用昂贵的矩阵计算在模拟一张字典查表</strong>。
      Engram 把这张“巨型静态短语字典”显式独立出来，挂在浅中层（DeepSeek-V4.1 放在 <strong>Layer 1 和 Layer 14</strong>），让网络查表得知识、算力做推理。
    </div>

    <h2 id="who-invented">2. 谁发明的 Engram？</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>维度</th><th>提出者</th><th>时间与出处</th><th>核心贡献</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>神经科学词源</strong></td>
            <td><strong>Richard Semon</strong>（德国生物学家、进化论学者）</td>
            <td>1904 年，《<em>Die Mneme</em>》</td>
            <td>首次创造 <em>engram</em> 一词，用来描述生物体中持久化的记忆物理痕迹；后来 Karl Lashley 等神经科学家沿用此术语寻找“大脑记忆印记”。</td>
          </tr>
          <tr>
            <td><strong>大模型 Engram 架构</strong></td>
            <td><strong>DeepSeek-AI 与北京大学联合研究团队</strong><br/>（一作 Xin Cheng，作者含 Rui Tian、Wangding Zeng、Damai Dai、Huishuai Zhang、Dongyan Zhao、Wenfeng Liang 等 21 位作者）</td>
            <td>2026 年 1 月，论文<br/>《<em>Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models</em>》</td>
            <td>首次将可扩展 O(1) 多头 N-gram 哈希查表系统性地与 MoE 结合，提出词表归一化压缩、多头素数哈希、上下文门控融合，并证明了与稀疏算力的 U 形最优配比规律，随后工程化落地到 DeepSeek-V4.1 系列模型中。</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h2 id="how-engram-works">3. Engram 怎么工作？（全链路原理）</h2>
    <p>在 <code>DeepSeek-V4.1-Flash-1214</code> 中，Engram 挂载于 <code>engram_layer_ids = [1, 14]</code>，每张表有约 <strong>3.84 亿行</strong>（<code>384,006,168</code> 与 <code>384,016,682</code> 行），每行 <code>head_dim = 256</code> 个 FP8 元素 + 8 字节 UE8M0 块缩放因子 = <strong>264 字节/行</strong>，两张表合计约 <strong>189.12 GiB</strong>。</p>

    <div class="diagram-box">
      <div class="diagram-title">Engram 在线推理 5 步流水线（单 Token / 整块 Prefill 通用）</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">01 · 词表归一化</div>
          <div class="step-title">Compressed Token Map</div>
          <div class="step-desc">把原始 token ID 映射到 <code>99,092</code> 个语义折叠桶（忽略大小写/重音/多余空白），提升 N-gram 命中率。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">02 · 滚动多头哈希</div>
          <div class="step-title">EngramHasher</div>
          <div class="step-desc">对 2/3/4-gram 乘以层专属奇数乘子并逐位 XOR，再对 <code>n_heads=8</code> 个互异大素数取模并加偏移，得 <code>24</code> 个行号。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">03 · 异步 NVMe 预取</div>
          <div class="step-title">EngramTableNVMe</div>
          <div class="step-desc">早在 Layer 0 之前启动后台线程：先查内存 Clock LRU，未命中走 <code>O_DIRECT</code> 并发 <code>pread</code>，FP8 直转 BF16。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">04 · 线性投影</div>
          <div class="step-title">engram.wkv (可分片)</div>
          <div class="step-desc">把查到的 <code>24 × 256</code> 向量经 <code>wkv</code> 投影成 <code>(hc+1) × D</code>（含 4 条流的 Key 与 1 份共享 Value），多机时做分块 AllReduce。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">05 · 上下文门控注入</div>
          <div class="step-title">engram_gate_inject</div>
          <div class="step-desc">对 4 条 mHC 残差流分别计算 RMS 归一化点积 → signed-sqrt → Sigmoid 门控 <code>g</code>，执行 <code>h += g * v</code>。</div>
        </div>
      </div>
    </div>

    <div class="formula-box">
      # Engram 上下文门控公式（与 engine/src/kernels/csa2_attn.cu:869-915 逐行一致）<br/>
      ndot = ⟨ h_c ⊙ q_w[c] , k_c ⊙ k_w[c] ⟩ / ( RMS(h_c) · RMS(k_c) · √D )<br/>
      g_c  = sigmoid( sign(ndot) · √max(|ndot|, 1e-6) )<br/>
      h_c  ← h_c + g_c · v
      <span class="f-note">意义：即使 N-gram 哈希发生碰撞或短语在当前语境下不相关，门控 g_c 会用当前隐藏态 h_c 与记忆键 k_c 的语义对齐度自动抑制噪声，只把相关知识注入对应残差流。</span>
    </div>

    <h2 id="engram-code-walkthrough">4. 相关源码逐段精读</h2>

    <h3>4.1 离线准备：生成 <code>engram_meta.bin</code> 与 <code>.spke</code> 表</h3>
    <ul>
      <li><strong>词表折叠与乘子导出</strong>：<code>tools/quantizer/export_engram_meta.py</code>（<code>L20-L93</code>）复现官方 <code>NFKC → NFD → StripAccents → Lowercase → 空白归一</code> 流程，把原始词表压缩到 <code>99,092</code> 个等价类，并用 <code>np.random.default_rng(10007 * lid)</code> 生成每层 <code>max_ngram</code> 个奇数乘子，写入 <code>SPKM0001</code> 二进制文件。</li>
      <li><strong>NVMe 表重排</strong>：<code>tools/quantizer/quantize_1214.py</code> 的 <code>pack_engram_from_hf()</code>（<code>L713-L760</code>）流式读取 HF safetensors 中的 <code>engram.embed.weight</code> 与 <code>scale</code>，按行交错打包成 <code>256 B FP8 + 8 B UE8M0 = 264 B/行</code>，让在线查表时<strong>一次 4 KiB 磁盘读就能同时拿到数据和 scale</strong>，避免两次随机 IO。</li>
    </ul>

    <div class="code-card">
      <div class="code-header">
        <div class="code-file"><span class="code-lang">C++</span> engine/src/engram/engram.cpp · L708-L745 (EngramHasher::compute_hashes)</div>
        <button class="copy-btn" data-copy>复制</button>
      </div>
      <pre><code>for (int s = 0; s &lt; seqlen; ++s) {
    int pos = start_pos + s;
    int64_t rolling = 0;
    int col = 0;
    bool blocked = false;
    for (int shift = 0; shift &lt; max_ngram_size_; ++shift) {
        int32_t tok = pad_id_;
        // 遇到图像 token（image_mask）或越界立即阻断，防止视觉 token 污染文本 N-gram
        if (!blocked &amp;&amp; pos &gt;= shift &amp;&amp; (pos - shift) &lt; (int)token_history.size()) {
            int p_idx = pos - shift;
            bool is_img = (image_mask_history &amp;&amp; (*image_mask_history)[p_idx] != 0);
            int32_t raw_id = token_history[p_idx];
            if (is_img || raw_id &lt; 0 || raw_id &gt;= (int)token_map_.size()) blocked = true;
            else tok = token_map_[raw_id];
        } else {
            blocked = true;
        }
        int64_t prod = (int64_t)((uint64_t)(int64_t)tok * (uint64_t)mult[shift]);
        if (shift == 0) rolling = prod;
        else {
            rolling ^= prod;   // 2-gram, 3-gram, 4-gram 滚动异或
            for (int h = 0; h &lt; n_heads_; ++h) {
                int64_t p = layer_primes[shift - 1][h];
                int64_t rem = rolling % p;
                if (rem &lt; 0) rem += p;   // 严格对齐 Python 负数取模语义！
                out_hash_ids[(size_t)s * ncols + col] = rem + layer_offs[col];
                ++col;
            }
        }
    }
}</code></pre>
    </div>

    <h3>4.2 NVMe 并发查表、O_DIRECT 与两级常驻线程池</h3>
    <p>
      189 GiB 远超 128 GB 统一内存，<code>spark-lang</code> 绝不能用普通 <code>mmap</code> 或带页缓存的读取（否则 Linux Page Cache 会瞬间挤爆统一内存引发 OOM）。
      阅读 <code>engine/src/engram/engram.cpp</code> 时重点关注 4 个工程巧思：
    </p>
    <ul>
      <li><strong><code>O_DIRECT</code> + 尾部缓冲 fd 兜底</strong>（<code>L81-L187</code>）：绕过 OS 页缓存直接读 NVMe；当文件末尾不足 4096B 对齐时，99.99999% 的行仍走 <code>O_DIRECT</code>，仅最后半页回退到 <code>tail_fd_</code>，兼顾正确性与极限 IOPS。</li>
      <li><strong>两级常驻线程池（48 / 128 线程）</strong>（<code>engram.hpp:L73-L74</code>、<code>engram.cpp:L206-L312</code>）：零每步线程创建开销。Decode/Verify（<code>≤ 96 misses</code>）仅唤醒 48 线程，1 波 NVMe 队列即可取完；Prefill（<code>&gt; 96 misses</code>）唤醒全部 128 线程并先按行号排序（<code>L376-L380</code>）以打满约 526K 4KB 随机 IOPS。</li>
      <li><strong>固定内存上限的 Clock（二次机会 LRU）缓存</strong>（<code>L460-L523</code>）：由 <code>SPARK_ENGRAM_CACHE_MB</code> 控死 RAM 上限（<code>model_init.cpp:L391-L401</code>），先对本次 batch 去重再发 IO，热词直接零磁盘延迟命中；且读错的行（<code>ok_mask[i]==0</code>）绝不写入缓存。</li>
      <li><strong>FP8 E4M3FN + UE8M0 查表直转 BF16</strong>（<code>L544-L565</code>）：256 项静态 LUT 解码 FP8，乘以 <code>ue8m0_to_f32</code> 后直接舍入写 BF16，省掉中间 FP32 缓冲。</li>
    </ul>

    <h3>4.3 异步预取隐藏延迟 &amp; 门控注入 GPU Kernel</h3>
    <p>
      在 <code>engine/src/model/model_layers.cpp:L1581-L1620</code>，前向刚刚开始（还没跑 Layer 0）时，引擎就启动后台 <code>engram_prefetch</code> 异步任务：
      <strong>刻意按顺序先查 L1、再查 L14</strong>，因为 Layer 1 约 <code>1.6 ms</code> 后就要用到，不能让 <code>25 ms</code> 后才用到的 Layer 14 抢占 NVMe 队列深度！
      等 GPU 跑到 Layer 1 或 Layer 14 时（<code>model_layers.cpp:L1348-L1414</code>），直接 <code>future.get()</code> 拿走就绪的 BF16 向量，拷贝进 GPU，乘以 <code>engram.wkv</code>（多机按列分片 + 分块 AllReduce），最后调用 <code>csa2_attn.cu:L846-L916</code> 的 <code>engram_gate_inject_kernel</code> 完成 4 条 mHC 流的门控残差注入。
    </p>

    <div class="widget" id="engramWidget">
      <div class="widget-head">
        <div class="widget-title">🧪 交互实验：Engram N-gram 滚动哈希与 264B 磁盘偏移模拟</div>
        <span class="pill blue">对应 engram.cpp:L708-L745</span>
      </div>
      <div class="widget-controls">
        <span style="display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <label for="engramTokensInput">输入词序列（空格分隔）：</label>
          <input id="engramTokensInput" type="text" value="DeepSeek V4.1 Flash Engram" style="min-width: 240px;" />
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="engramHeadsSelect">头数 n_heads：</label>
          <select id="engramHeadsSelect">
            <option value="4">4 heads（精简预览）</option>
            <option value="8" selected>8 heads（1214 真实配置）</option>
          </select>
        </span>
        <button class="btn primary" id="engramRunBtn">计算哈希与磁盘偏移</button>
      </div>
      <div class="widget-output" id="engramWidgetOut"></div>
    </div>

    <div class="callout green">
      <div class="callout-title">✅ 读完本节后的代码定位清单</div>
      <ul>
        <li>哈希元数据导出：<code>tools/quantizer/export_engram_meta.py</code></li>
        <li>离线表打包：<code>tools/quantizer/quantize_1214.py</code>（<code>pack_engram_from_hf</code>）</li>
        <li>NVMe 引擎与哈希器：<code>engine/include/spark/engram.hpp</code> &amp; <code>engine/src/engram/engram.cpp</code></li>
        <li>模型挂载、异步预取与分片注入：<code>engine/src/model/model_init.cpp:L365-L415</code>、<code>model_layers.cpp:L1348-L1414</code>、<code>L1581-L1620</code></li>
        <li>GPU 门控 Kernel：<code>engine/src/kernels/csa2_attn.cu:L846-L916</code></li>
      </ul>
    </div>
  `
});
