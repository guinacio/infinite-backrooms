const roots = {
  openai: "https://api.openai.com/v1",
  anthropic: "https://api.anthropic.com/v1",
};
const loopback = ["127.0.0.1", "localhost", "[::1]"];

function customRoot(value) {
  let url;
  try {
    url = new URL(value);
  } catch {
    throw Error("Enter a valid API base URL including the version path.");
  }
  if (
    (url.protocol !== "https:" &&
      !(url.protocol === "http:" && loopback.includes(url.hostname))) ||
    url.username ||
    url.password ||
    url.href.includes("?") ||
    url.href.includes("#")
  )
    throw Error(
      "Use HTTPS or loopback HTTP without credentials, query or fragment.",
    );
  return url.href.replace(/\/+$/, "");
}

export function connection(
  { provider = "ollama", baseUrl, apiKey = "", reuseKey },
  current,
) {
  if (provider === "ollama") {
    const url = new URL(process.env.OLLAMA_URL || "http://127.0.0.1:11434");
    if (
      !loopback.includes(url.hostname) ||
      url.protocol !== "http:" ||
      url.username ||
      url.password
    )
      throw Error("Ollama must be local.");
    return { provider, root: url.origin };
  }
  if (
    typeof provider !== "string" ||
    (provider !== "custom" && !Object.hasOwn(roots, provider))
  )
    throw Error("Unknown provider");
  const root = provider === "custom" ? customRoot(baseUrl) : roots[provider];
  if (
    reuseKey &&
    current?.provider === provider &&
    current.root === root &&
    !apiKey
  )
    apiKey = current.apiKey;
  if (!apiKey && provider === "anthropic")
    apiKey = process.env.ANTHROPIC_API_KEY || "";
  if (!apiKey && provider === "openai")
    apiKey = process.env.OPENAI_API_KEY || "";
  if (typeof apiKey !== "string" || !/^[!-~]{0,4096}$/.test(apiKey))
    throw Error("Invalid API key format.");
  if (!apiKey && provider !== "custom")
    throw Error("Enter your provider API key.");
  return { provider, root, apiKey };
}

async function request({ provider, root, apiKey }, path, signal, payload) {
  const headers = {
    Accept:
      payload && provider !== "ollama"
        ? "text/event-stream"
        : "application/json",
  };
  if (provider === "anthropic") {
    headers["x-api-key"] = apiKey;
    headers["anthropic-version"] = "2023-06-01";
  } else if (apiKey) headers.Authorization = "Bearer " + apiKey;
  if (payload) headers["Content-Type"] = "application/json";
  let response;
  try {
    response = await fetch(root + path, {
      method: payload ? "POST" : "GET",
      headers,
      signal,
      redirect: "error",
      body: JSON.stringify(payload),
    });
  } catch {
    throw Error(
      signal.aborted
        ? "Provider request cancelled or timed out."
        : "Cannot reach provider. Check the endpoint.",
    );
  }
  // Never forward raw upstream diagnostics or echoed credentials to the UI.
  if (!response.ok) {
    await response.body?.cancel();
    const hint = [401, 403].includes(response.status)
      ? "Check API key and permissions."
      : response.status === 429
        ? "Check rate limits and quota."
        : "Check the endpoint and model.";
    throw Error("Provider HTTP " + response.status + ". " + hint);
  }
  return response;
}
function parse(raw, config) {
  try {
    const obj = JSON.parse(raw);
    if (
      !obj ||
      obj.error ||
      (config.apiKey?.length >= 8 &&
        JSON.stringify(obj).includes(config.apiKey))
    )
      throw Error();
    return obj;
  } catch {
    throw Error("Invalid or failed provider response.");
  }
}
export async function listModels(config, signal) {
  const local = config.provider === "ollama";
  const r = await request(
    config,
    local ? "/api/tags" : "/models",
    signal
      ? AbortSignal.any([signal, AbortSignal.timeout(8000)])
      : AbortSignal.timeout(8000),
  );
  const data = parse(await r.text(), config);
  const ids = local
    ? data.models
        ?.filter(
          (m) =>
            m.size > 0 &&
            !m.remote_host &&
            !m.remote_model &&
            !/(?:^|[-:])cloud(?:$|[-:])/i.test(m.name),
        )
        .map((m) => m.name)
    : data.data?.map((m) => m.id);
  if (!Array.isArray(ids)) throw Error("Model list unavailable.");
  return ids
    .filter((id) => typeof id === "string" && id.length <= 180)
    .slice(0, 1000)
    .sort();
}
export async function stream(
  config,
  model,
  [system, prompt],
  limit,
  signal,
  emit,
  background = false,
) {
  const local = config.provider === "ollama",
    claude = config.provider === "anthropic",
    openai = config.provider === "openai";
  const body = {
    model,
    stream: true,
    messages: [{ role: "user", content: prompt }],
  };
  if (claude) {
    if (background) body.thinking = { type: "disabled" };
    body.system = system;
    body.max_tokens = limit;
  } else {
    body.messages.unshift({ role: "system", content: system });
    if (local) {
      body.options = { num_predict: limit };
      if (background)
        body.think = /^gpt-oss(?:[:.-]|$)/i.test(model) ? "low" : false;
    } else {
      if (background && openai && /^(gpt-5|o[134])(?:[.-]|$)/.test(model))
        body.reasoning_effort = "low";
      body[openai ? "max_completion_tokens" : "max_tokens"] = limit;
      if (openai || config.provider === "custom")
        body.stream_options = { include_usage: true };
    }
  }
  const r = await request(
    config,
    local ? "/api/chat" : claude ? "/messages" : "/chat/completions",
    signal,
    body,
  );
  let pending = "",
    text = "",
    thinking = "",
    input = 0,
    output = 0,
    finish = "",
    total = 0,
    done = false;
  function consume(row) {
    row = row.trim();
    if (!row || (!local && !row.startsWith("data:"))) return;
    if (!local) row = row.slice(5).trim();
    if (row === "[DONE]") {
      done = true;
      return;
    }
    const j = parse(row, config),
      delta = j.choices?.[0]?.delta;
    let piece = "",
      thought = "";
    if (local) {
      piece = j.message?.content;
      thought = j.message?.thinking;
      if (j.done) {
        done = true;
        finish = j.done_reason;
        input = j.prompt_eval_count;
        output = j.eval_count;
      }
    } else if (claude) {
      if (j.type === "message_start") {
        const u = j.message?.usage || {};
        input =
          (u.input_tokens || 0) +
          (u.cache_read_input_tokens || 0) +
          (u.cache_creation_input_tokens || 0);
      }
      if (j.type === "message_delta") {
        finish = j.delta?.stop_reason ?? finish;
        output = j.usage?.output_tokens ?? output;
      }
      if (j.type === "message_stop") done = true;
      if (j.type === "content_block_delta") {
        if (j.delta?.type === "text_delta") piece = j.delta.text;
        if (j.delta?.type === "thinking_delta") thought = j.delta.thinking;
      }
    } else {
      finish = j.choices?.[0]?.finish_reason ?? finish;
      piece = delta?.content;
      if (config.provider === "custom") thought = delta?.reasoning_content;
      if (j.usage) {
        total = j.usage.total_tokens;
        input = j.usage.prompt_tokens;
        output = j.usage.completion_tokens;
      }
    }
    if (typeof piece === "string") text += piece;
    if (typeof thought === "string") thinking += thought;
    if (text.length + thinking.length > limit * 16 + 512)
      throw Error("Provider exceeded response limit.");
    if (piece || thought) emit({ text, thinking });
  }
  for await (const chunk of r.body.pipeThrough(new TextDecoderStream())) {
    pending += chunk;
    if (pending.length > 2_000_000) throw Error("Provider frame too large.");
    const rows = pending.split("\n");
    pending = rows.pop();
    for (const row of rows) consume(row);
    if (done) break;
  }
  if (pending && !done) consume(pending);
  // Completion/output counts already include reasoning. Never add the
  // reasoning breakdown on top of the provider total.
  const usage =
    Number.isSafeInteger(total) && total > 0
      ? total
      : Number.isSafeInteger(input) &&
          input > 0 &&
          Number.isSafeInteger(output) &&
          output >= 0
        ? input + output
        : null;
  let failure;
  if (!done) failure = "Provider stream interrupted before completion.";
  else if (!finish && Number.isSafeInteger(output) && output >= limit)
    failure =
      "Output limit reached without a finish reason. Incomplete text discarded.";
  else if (finish && !["stop", "end_turn", "stop_sequence"].includes(finish))
    failure = [
      "length",
      "max_tokens",
      "model_context_window_exceeded",
    ].includes(finish)
      ? "Output limit reached (" + finish + "). Incomplete text discarded."
      : "Provider stopped generation (" +
        ([
          "refusal",
          "content_filter",
          "tool_calls",
          "tool_use",
          "pause_turn",
        ].includes(finish)
          ? finish
          : "unexpected finish") +
        ").";
  else if (!text.trim())
    failure = thinking.trim()
      ? "Provider returned thinking only."
      : "Provider returned empty text.";
  if (failure) throw Object.assign(Error(failure), { usage });
  return { text: text.trim(), thinking: thinking.trim(), usage };
}
