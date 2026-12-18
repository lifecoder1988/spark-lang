window.SPARK_GUIDE_CHAPTERS.push({
  id: 'rdma',
  group: '推理引擎核心',
  order: 9,
  title: '多机并行切分与 RoCE v2 RDMA 集群',
  shortTitle: 'RoCE v2 RDMA 与并行切分',
  icon: '🌐',
  status: 'ready',
  readingTime: '14 分钟',
  keywords: ['RDMA', 'RoCE v2', 'ConnectX-7', 'AllReduce', 'TP_EP_2X', 'EP_3X', 'TP=3', 'dual-rail', 'triangle', 'cluster_control', 'rdma_comm', 'CtrlHeader'],
  summary: '讲透 2× Spark 双轨直连与 3× Spark 无交换机三角直连的硬件拓扑、权重并行切分矩阵、ConnectX-7 RoCE v2 预注册 MR / 双轨条带化 / 1-RTT 融合 add3 以及零空转控制面。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 08</span>
      <span class="pill blue">ConnectX-7 200GbE RoCE v2</span>
      <span class="pill green">2 机双轨 400GbE · 3 机无交换机三角直连</span>
    </div>
    <h1>多机并行切分与 RoCE v2 RDMA 集群通信全解</h1>
    <p class="lead">
      每台 DGX Spark 配备双口 200GbE ConnectX-7 网卡，不需要昂贵的 InfiniBand/以太网交换机就能直连成 2 机或 3 机集群。
      但 Decode 阶段每层 AllReduce 只有 <strong>10 KiB</strong>（<code>5120 × BF16</code>），40 层就是 40–80 次集体通信——只要单次 RTT 多 50 微秒，吞吐就会腰斩。
      本节拆解 <code>spark-lang</code> 如何在切分策略与 <code>libibverbs</code> 底层两头同时榨干延迟。
    </p>

    <h2 id="parallel-sharding">1. 两种集群拓扑：权重怎么切？每层通信几次？</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>权重 / 模块</th><th>2× Spark (<code>TP_EP_2X</code>)</th><th>3× Spark (<code>EP_3X</code> / <code>Native-TP3</code>)</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Embed / LM Head</strong></td>
            <td>按词表行切分（各持 1/2），嵌入后 1 次 AllReduce，Head 输出 GPU 局部 Argmax + 12B 合并</td>
            <td>按词表行切分（各持 1/3），同样局部 Argmax 零全词表 AllGather</td>
          </tr>
          <tr>
            <td><strong>Attention (<code>wq/wkv/wo</code>)</strong></td>
            <td>按头 / <code>o_groups</code> 做 <strong>TP=2 切分</strong>（<code>tp_attn=true</code>），<code>wo_b</code> 后每层需 <strong>1 次 Attn AllReduce</strong></td>
            <td>默认全副本无通信（<code>!tp_attn</code>），<strong>Attention 零 RDMA 通信</strong>，且允许将 <code>wo_a/wo_b</code> 折叠进 Graph B！</td>
          </tr>
          <tr>
            <td><strong>384 路由 MoE 专家</strong></td>
            <td><strong>EP=2</strong>（每机 192 专家，EXL3 ~2.85 bpw）+ <strong>Shared Experts 切分</strong> → FFN 末合 1 次 AllReduce</td>
            <td><strong>EP=3</strong>（每机 128 专家）或 <strong>Native TP=3</strong>（<code>w1/w3</code> 行切、<code>w2</code> 32 对齐列切，无损 MXFP4）→ FFN 末 1 次 AllReduce</td>
          </tr>
          <tr>
            <td><strong>Engram <code>wkv</code></strong></td>
            <td>默认按 24 哈希列切分（每机只查 12 列 NVMe + 1 次分块 AllReduce），省一半 SSD IOPS</td>
            <td>默认按 24 哈希列切 3 份（每机仅查 8 列 NVMe），NVMe 并发度直接 3×</td>
          </tr>
          <tr>
            <td><strong>单层 RDMA 次数</strong></td>
            <td><strong>2 次 / 层</strong>（Attn + FFN，共 ~80 次/步）</td>
            <td><strong>仅 1 次 / 层</strong>（纯 FFN，共 40 次/步——延迟减半！）</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h2 id="roce-topology">2. 物理直连拓扑与自动 GID 子网配对（<code>rdma_comm.cpp</code>）</h2>
    <div class="diagram-box">
      <div class="diagram-title">无交换机直连拓扑：2 机双轨 vs 3 机全互联三角</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">2× Spark · 400GbE 双轨</div>
          <div class="step-title">Node A ⇄ Node B (2 条线)</div>
          <div class="step-desc">两台机器的 Port 0 ↔ Port 0、Port 1 ↔ Port 1 形成两条独立子网直连。小包（Decode）走低延迟单轨；大包（<code>≥ SPARK_RDMA_DUAL_KB</code>，默认 32–64 KiB）自动 <strong>50/50 双轨同时条带发送</strong>！</div>
        </div>
        <div class="flow-node">
          <div class="step-num">3× Spark · 1-RTT 三角</div>
          <div class="step-title">A ↔ B, B ↔ C, C ↔ A</div>
          <div class="step-desc">每台 2 个 CX7 口分别直连另外两台，构成无交换机全互联三角形！<code>rdma_comm.cpp</code> 建链时交换 <code>RailListMsg</code>，按 <strong>IPv4-mapped RoCE v2 GID /24 子网前缀</strong> 自动配对物理口，绝不会发错网口。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">3 机零转发 AllReduce</div>
          <div class="step-title">1-RTT + GPU Fused add3</div>
          <div class="step-desc">传统 Ring-AllReduce 在 3 机上需要 4 跳；三角直连下三台机器 <strong>1 个 RTT 同时互发</strong>各自全量 10 KiB 分片，收齐后调用融合 CUDA Kernel <code>add3(self, peer1, peer2)</code> 一步求和！</div>
        </div>
      </div>
    </div>

    <h3>四大底层 RDMA 极速设计（读 <code>engine/src/comm/rdma_comm.cpp</code> 必看）</h3>
    <ul>
      <li><strong>预注册固定 8 MiB Staging MR</strong>（<code>L34</code>）：每对 peer 每条轨道在启动时 <code>ibv_reg_mr</code> 预注册一块 <code>8 MiB</code> 持久化内存区，推理热路径绝不动态注册内存；Prefill 超长张量在调用侧自动分块（≤ 64 行 FP32 / ≤ 160 行 BF16）以永不越界。</li>
      <li><strong>默认 BF16-wire AllReduce</strong>（<code>SPARK_RDMA_FP32=0</code>）：相比 FP32，在线路上传输量直接砍半（<code>20 KiB → 10 KiB</code>），在 <code>sm_121a</code> 融合 <code>add3</code> 内用 FP32 累加保证精度无损。</li>
      <li><strong>TCP 建链 + RDMA 数据面 + 自动降级</strong>：启动时通过 <code>TCP_NODELAY</code> 控制 socket 交换 <code>RdmaHandshake</code>（<code>qpn / psn / gid / rkey / recv_vaddr / active_mtu</code>）；在无 CX7 网卡或本机开发测试时通过 <code>comm_factory.cpp</code> 无缝降级到 <code>tcp_comm.cpp</code>。</li>
      <li><strong>集群配置一致性哈希拦截</strong>（<code>runtime_config.hpp:L72</code>）：启动时各节点交换 <code>cluster_consistency_hash()</code>，如果某台机器漏配了 <code>SPARK_RDMA_FP32</code>、<code>SPARK_EXPERT_TOPP</code> 等影响集合通信或数值的环境变量，立即快速报错拒绝启动，杜绝静默死锁或数值分叉。</li>
    </ul>

    <h2 id="cluster-control">3. 零空转控制面（<code>cluster_control.hpp / .cpp</code>）</h2>
    <p>
      多机服务化部署时，只有 <strong>Rank 0</strong> 跑 <code>OpenAIServer</code> 接收用户 HTTP 请求；Worker 节点（Rank 1 / 2）空闲时如果用 RDMA 忙轮询 CQ，会把 CPU 核烧到 100%。
      因此 <code>spark-lang</code> 专门把控制面拆进独立模块 <code>engine/src/server/cluster_control.cpp</code>：
    </p>
    <ul>
      <li>Rank 0 通过 <strong>64 字节定长 <code>CtrlHeader</code></strong>（4 种魔数：<code>0x53504B31</code> 单请求、<code>32</code> 批处理、<code>33</code> 心跳保活、<code>34</code> 优雅关机）广播给 Worker。</li>
      <li>Worker 调用 <code>recv_ctrl_blocking()</code>（<code>rdma_comm.cpp:L116-L139</code>），底层使用操作系统 <strong><code>poll(&amp;pfd, 1, -1)</code> 阻塞休眠</strong>，空闲时 <strong>0% CPU 占用</strong>，请求到达微秒级唤醒并立刻进入 RDMA 数据面高速推理。</li>
    </ul>

    <div class="widget" id="rdmaWidget">
      <div class="widget-head">
        <div class="widget-title">🧪 交互实验：集群拓扑与单步 RDMA 通信账本计算器</div>
        <span class="pill blue">对比 2× TP_EP_2X vs 3× EP_3X/TP3</span>
      </div>
      <div class="widget-controls">
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="rdmaTopo">拓扑：</label>
          <select id="rdmaTopo">
            <option value="3x" selected>3× Spark (EP_3X / Native-TP3, 1-RTT 三角)</option>
            <option value="2x">2× Spark (TP_EP_2X, 双轨 400GbE)</option>
          </select>
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="rdmaM">本步 Token 数 M：<strong id="rdmaMVal">6</strong></label>
          <input id="rdmaM" type="range" min="1" max="512" step="1" value="6" />
        </span>
        <span style="display:inline-flex;align-items:center;gap:6px;">
          <label for="rdmaWire">线缆精度：</label>
          <select id="rdmaWire">
            <option value="bf16" selected>BF16-wire (默认)</option>
            <option value="fp32">FP32-wire (SPARK_RDMA_FP32=1)</option>
          </select>
        </span>
      </div>
      <div class="widget-output" id="rdmaWidgetOut"></div>
    </div>
  `
});
