window.SPARK_GUIDE_CHAPTERS.push({
  id: 'serving',
  group: '硬件算子与工程实战',
  order: 13,
  title: 'OpenAI 服务层、DSML 工具调用与受限解码',
  shortTitle: 'OpenAI 服务与受限解码',
  icon: '🔌',
  status: 'ready',
  readingTime: '13 分钟',
  keywords: ['OpenAI', 'HTTP', 'SSE', 'http_server', 'http_codec', 'tokenizer', 'DSML', 'tool_parser', 'ToolStreamParser', 'JsonSchemaConstrainedDecoder', 'PDA', 'response_format'],
  summary: '拆解 Rank 0 零依赖 OpenAI HTTP/SSE 网关、纯 C++ BPE Tokenizer、DeepSeek DSML 工具调用流式解析器以及基于下推自动机（PDA）的 JSON Schema 受限解码器。',
  html: `
    <div class="hero-tag-row">
      <span class="pill amber">专题 12</span>
      <span class="pill blue">Layer 4 接入层 + Layer 1 纯 CPU 解析</span>
      <span class="pill green">SSE 流式 · DSML · 严格 JSON Schema PDA</span>
    </div>
    <h1>OpenAI 服务层、DSML 工具调用与受限解码</h1>
    <p class="lead">
      <code>spark-lang</code> 没有任何 Python FastAPI/vLLM 胶水层——整个 OpenAI 兼容服务端（<code>/v1/chat/completions</code>、<code>/v1/models</code>、SSE 流式输出、多轮工具调用、JSON Schema 严格受限解码）
      全部用纯 C++20 编写，直接嵌在 <code>spark-infer serve</code> 的 Rank 0 进程中。
    </p>

    <h2 id="serving-pipeline">1. 一条 HTTP 请求从进来到流式返回的全貌</h2>
    <div class="diagram-box">
      <div class="diagram-title">Rank 0 接入层与推理层协同（engine/src/server/）</div>
      <div class="flow-steps">
        <div class="flow-node">
          <div class="step-num">01 · 安全解析</div>
          <div class="step-title">http_server &amp; codec</div>
          <div class="step-desc">解析 HTTP/1.1 请求（严禁 <code>Content-Length</code> 与 <code>Transfer-Encoding</code> 并存防请求走私），校验 <code>SPARK_API_KEY</code>，入限流队列（<code>max_conns / max_queue</code>）。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">02 · 模板与编码</div>
          <div class="step-title">Tokenizer + ChatRender</div>
          <div class="step-desc">渲染 DeepSeek-V4.1 官方对话格式（<code>&lt;｜System｜&gt;</code>、<code>## Tools</code>、<code>reasoning_effort</code>）；用户文本强制 <code>allow_special=false</code> 防控制 Token 注入！</div>
        </div>
        <div class="flow-node">
          <div class="step-num">03 · 广播与受限解码</div>
          <div class="step-title">CtrlHeader + PDA Mask</div>
          <div class="step-desc">Rank 0 通过 <code>cluster_control</code> 唤醒 Worker；若带 <code>response_format</code>，挂载 <code>JsonSchemaConstrainedDecoder</code> 逐词屏蔽非法 logit 为 <code>-∞</code>。</div>
        </div>
        <div class="flow-node">
          <div class="step-num">04 · 增量流式拆解</div>
          <div class="step-title">ToolStreamParser → SSE</div>
          <div class="step-desc">将原始模型输出实时切分为 <code>reasoning_content</code>、<code>content</code> 与 OpenAI 标准 <code>tool_calls</code>，缓存残缺标签前缀，绝不向客户端泄露半截 <code>&lt;/think&gt;</code> 或 DSML 源码。</div>
        </div>
      </div>
    </div>

    <h2 id="tool-stream-parser">2. DSML 工具调用与 <code>ToolStreamParser</code> 状态机（<code>tool_parser.hpp</code>）</h2>
    <p>
      DeepSeek-V4.1 原生使用 <code>&lt;think&gt;...&lt;/think&gt;</code> 输出思维链，并用 <strong>DSML</strong>（DeepSeek Markup Language，精确语法为 <code>&lt;｜DSML｜ calls&gt;</code> / <code>&lt;｜DSML｜ invoke name="..."&gt;</code> / <code>&lt;｜DSML｜ parameter name="..." string="true"&gt;</code>）表达工具调用。
      流式生成时，一个控制标签常常被切在两个 BPE Token 之间。<code>ToolStreamParser</code> 用四阶段状态机（<code>Thinking → Content → ToolCalls → Done</code>）配合前缀缓冲 <code>flush_safe_prefix()</code> 解决了标签撕裂问题：
    </p>
    <ul>
      <li><strong>只放行“安全前缀”</strong>：若缓冲区尾部可能是 <code>&lt;/think&gt;</code> 或 <code>&lt;｜DSML｜</code> 的前缀，暂时扣留等待下一个 chunk，直到确认不是标签才推出 <code>DeltaKind::Reasoning</code> 或 <code>DeltaKind::Content</code>。</li>
      <li><strong>完整解析后发射结构化工具调用</strong>：收到完整的 <code>invoke</code> 块后解析参数为标准 JSON 字符串，以 <code>DeltaKind::ToolCallComplete</code> 封装成 OpenAI 格式 <code>{"id":"call_spark_1","type":"function",...}</code> 推送。</li>
    </ul>

    <div class="widget" id="dsmlWidget">
      <div class="widget-head">
        <div class="widget-title">🧪 交互实验：ToolStreamParser 流式分流演示（Reasoning / Content / ToolCall）</div>
        <span class="pill blue">对应 engine/src/server/tool_parser.cpp</span>
      </div>
      <div class="widget-controls">
        <span style="display:inline-flex;align-items:center;gap:6px;flex:1;">
          <label for="dsmlPreset">测试样本：</label>
          <select id="dsmlPreset">
            <option value="tool" selected>思维链 + 文本 + DSML 工具调用</option>
            <option value="chat">纯思维链 + 常规回答</option>
            <option value="multi">连续双工具调用</option>
          </select>
        </span>
        <button class="btn primary" id="dsmlRunBtn">解析分流结果</button>
      </div>
      <div class="widget-output" id="dsmlWidgetOut"></div>
    </div>

    <h2 id="constrained-decoder">3. 严格 JSON Schema 受限解码器（<code>constrained_decoder.hpp</code>）</h2>
    <p>
      当用户传入 <code>response_format: {"type": "json_schema", "json_schema": {"strict": true, ...}}</code> 时，如何保证 100% 输出合法且符合 Schema 的 JSON？
      <code>JsonSchemaConstrainedDecoder</code> 在纯 CPU 侧（Layer 1）实现了一套工业级 <strong>增量字节级下推自动机（Incremental PDA）</strong>：
    </p>
    <ul>
      <li><strong>词表一次性预索引（<code>VocabByteIndex</code>）</strong>：启动时把整个词表预处理成 <code>by_first_byte[256]</code> 首字节分桶表、<code>is_plain_utf8_str_safe</code>（不含引号/反斜杠/控制字符的安全字符串快路径）和 <code>utf8_char_len</code>（O(1) 校验 <code>maxLength</code>）。</li>
      <li><strong>完整 Schema 特性</strong>：支持 <code>object / array / string / number / integer / boolean / null</code>、<code>required</code>、<code>additionalProperties</code>、<code>enum / const</code>、<code>anyOf / oneOf</code> 以及带循环防爆 <code>ref_memo</code> 的 <code>$ref</code>！</li>
      <li><strong>思维链无缝衔接（<code>wait_for_think_end</code>）</strong>：开启 Thinking 模式时，PDA 会保持休眠放行自由思考，直到检测到 <code>&lt;/think&gt;</code> 后才瞬间激活 JSON 语法约束！</li>
      <li><strong>为什么受限解码必须关 DSpark 并强制 Rank 0 采样？</strong>（见 <code>model_generate.cpp:L94-L98</code>）：因为每个 token 的合法性依赖实时 PDA 状态栈，草稿头不知道语法掩码会大量白猜；且多机场景下必须在 Rank 0 执行 <code>mask_logits()</code> + 采样再广播，确保全部节点永远锁步。</li>
    </ul>
  `
});
