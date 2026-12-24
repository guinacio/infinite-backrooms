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
  if (provider === "ollama") return { provider };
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
  if (typeof apiKey !== "string" || !/^[!-~]{0,4096}$/.test(apiKey))
    throw Error("Invalid API key format.");
  if (!apiKey && provider !== "custom")
    throw Error("Enter your provider API key.");
  return { provider, root, apiKey };
}

async function request({ provider, root, apiKey }, path, signal, payload) {
  const headers = { Accept: "application/json" };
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
  try {
    const raw = await response.text();
    if (apiKey?.length >= 8 && raw.includes(apiKey)) throw Error();
    return JSON.parse(raw);
  } catch {
    throw Error("Invalid provider response.");
  }
}

export async function listModels(config) {
  const result = await request(config, "/models", AbortSignal.timeout(5000));
  if (!Array.isArray(result.data)) throw Error("Model list unavailable.");
  return result.data
    .map((m) => m?.id)
    .filter((id) => typeof id === "string" && id.length && id.length <= 256)
    .sort();
}

export async function generate(config, model, messages, signal) {
  if (config.provider === "anthropic") {
    const result = await request(config, "/messages", signal, {
      model,
      max_tokens: 1024,
      system: messages[0].content,
      messages: messages.slice(1),
    });
    return result.content?.find((block) => block.type === "text")?.text;
  }
  const result = await request(config, "/chat/completions", signal, {
    model,
    messages,
    ...(config.provider === "openai"
      ? {
          max_completion_tokens: 2048,
          response_format: { type: "json_object" },
        }
      : { max_tokens: 1024 }),
  });
  return result.choices?.[0]?.message?.content;
}
