import type { ModelDefinitionConfig } from "openclaw/plugin-sdk/provider-model-types";
import {
  fetchWithSsrFGuard,
  ssrfPolicyFromHttpBaseUrlAllowedHostname,
} from "openclaw/plugin-sdk/ssrf-runtime";
import { normalizeLowercaseStringOrEmpty } from "openclaw/plugin-sdk/text-runtime";
import { isHuggingfaceModelDiscoveryTestEnvironment } from "./model-discovery-env.js";

export const HUGGINGFACE_BASE_URL = "https://router.huggingface.co/v1";
export const HUGGINGFACE_POLICY_SUFFIXES = ["preferred", "fastest", "cheapest"] as const;
export const HUGGINGFACE_DYNAMIC_ROUTE_SUFFIXES = HUGGINGFACE_POLICY_SUFFIXES;
export const HUGGINGFACE_DISCOVERY_TIMEOUT_MS = 30_000;

const HUGGINGFACE_DEFAULT_COST = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
};

const HUGGINGFACE_DEFAULT_CONTEXT_WINDOW = 131072;
const HUGGINGFACE_DEFAULT_MAX_TOKENS = 8192;

type HFModelEntry = {
  id: string;
  owned_by?: string;
  name?: string;
  title?: string;
  display_name?: string;
  architecture?: {
    input_modalities?: string[];
  };
  providers?: Array<{
    provider?: string;
    id?: string;
    name?: string;
    status?: string;
    context_length?: number;
  }>;
};
type HFProviderEntry = NonNullable<HFModelEntry["providers"]>[number];

type OpenAIListModelsResponse = {
  data?: HFModelEntry[];
};

export const HUGGINGFACE_MODEL_CATALOG: ModelDefinitionConfig[] = [
  {
    id: "deepseek-ai/DeepSeek-R1",
    name: "DeepSeek R1",
    reasoning: true,
    input: ["text"],
    contextWindow: 131072,
    maxTokens: 8192,
    cost: { input: 3.0, output: 7.0, cacheRead: 3.0, cacheWrite: 3.0 },
  },
  {
    id: "deepseek-ai/DeepSeek-V3.1",
    name: "DeepSeek V3.1",
    reasoning: false,
    input: ["text"],
    contextWindow: 131072,
    maxTokens: 8192,
    cost: { input: 0.6, output: 1.25, cacheRead: 0.6, cacheWrite: 0.6 },
  },
  {
    id: "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    name: "Llama 3.3 70B Instruct Turbo",
    reasoning: false,
    input: ["text"],
    contextWindow: 131072,
    maxTokens: 8192,
    cost: { input: 0.88, output: 0.88, cacheRead: 0.88, cacheWrite: 0.88 },
  },
  {
    id: "openai/gpt-oss-120b",
    name: "GPT-OSS 120B",
    reasoning: false,
    input: ["text"],
    contextWindow: 131072,
    maxTokens: 8192,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  },
  {
    id: "Qwen/Qwen3.5-9B",
    name: "Qwen 3.5 9B",
    reasoning: true,
    input: ["text"],
    contextWindow: 262144,
    maxTokens: 8192,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  },
];

export function isHuggingfacePolicyLocked(modelRef: string): boolean {
  const ref = modelRef.trim();
  return HUGGINGFACE_POLICY_SUFFIXES.some((suffix) => ref.endsWith(`:${suffix}`) || ref === suffix);
}

export function buildHuggingfaceModelDefinition(
  model: (typeof HUGGINGFACE_MODEL_CATALOG)[number],
): ModelDefinitionConfig {
  return {
    id: model.id,
    name: model.name,
    reasoning: model.reasoning,
    input: model.input,
    cost: model.cost,
    contextWindow: model.contextWindow,
    maxTokens: model.maxTokens,
  };
}

function isReasoningModelHeuristic(modelId: string): boolean {
  const lower = normalizeLowercaseStringOrEmpty(modelId);
  return (
    lower.includes("r1") ||
    lower.includes("qwen3") ||
    lower.includes("reason") ||
    lower.includes("thinking") ||
    lower.includes("reasoner") ||
    lower.includes("grok") ||
    lower.includes("qwq")
  );
}

function inferredMetaFromModelId(id: string): { name: string; reasoning: boolean } {
  const base = id.split("/").pop() ?? id;
  const reasoning = isReasoningModelHeuristic(id);
  const name = base.replace(/-/g, " ").replace(/\b(\w)/g, (c) => c.toUpperCase());
  return { name, reasoning };
}

function displayNameFromApiEntry(entry: HFModelEntry, inferredName: string): string {
  const fromApi =
    (typeof entry.name === "string" && entry.name.trim()) ||
    (typeof entry.title === "string" && entry.title.trim()) ||
    (typeof entry.display_name === "string" && entry.display_name.trim());
  if (fromApi) {
    return fromApi;
  }
  if (typeof entry.owned_by === "string" && entry.owned_by.trim()) {
    const base = entry.id.split("/").pop() ?? entry.id;
    return `${entry.owned_by.trim()}/${base}`;
  }
  return inferredName;
}

function hasRouteSuffix(modelId: string): boolean {
  return modelId.lastIndexOf(":") > modelId.lastIndexOf("/");
}

function normalizeProviderRouteSuffix(provider: HFProviderEntry): string | null {
  const raw =
    (typeof provider.provider === "string" && provider.provider.trim()) ||
    (typeof provider.id === "string" && provider.id.trim()) ||
    (typeof provider.name === "string" && provider.name.trim()) ||
    "";
  const suffix = normalizeLowercaseStringOrEmpty(raw);
  return /^[a-z0-9][a-z0-9._-]*$/.test(suffix) ? suffix : null;
}

function isLiveProviderRoute(provider: HFProviderEntry): boolean {
  const status = normalizeLowercaseStringOrEmpty(provider.status);
  return !status || status === "live" || status === "available";
}

function routeVariantName(name: string, suffix: string): string {
  if (suffix === "preferred") {
    return `${name} (preferred route)`;
  }
  if (suffix === "fastest" || suffix === "cheapest") {
    return `${name} (${suffix})`;
  }
  return `${name} (${suffix})`;
}

function buildRouteVariantModelDefinition(
  base: ModelDefinitionConfig,
  suffix: string,
  contextWindow?: number,
): ModelDefinitionConfig {
  return {
    ...base,
    id: `${base.id}:${suffix}`,
    name: routeVariantName(base.name, suffix),
    contextWindow: contextWindow ?? base.contextWindow,
  };
}

function appendRouteVariants(params: {
  target: ModelDefinitionConfig[];
  base: ModelDefinitionConfig;
  providers: HFProviderEntry[];
}) {
  if (hasRouteSuffix(params.base.id)) {
    return;
  }

  const seenSuffixes = new Set<string>();
  for (const suffix of HUGGINGFACE_DYNAMIC_ROUTE_SUFFIXES) {
    seenSuffixes.add(suffix);
    params.target.push(buildRouteVariantModelDefinition(params.base, suffix));
  }

  for (const provider of params.providers ?? []) {
    if (!isLiveProviderRoute(provider)) {
      continue;
    }
    const suffix = normalizeProviderRouteSuffix(provider);
    if (!suffix || seenSuffixes.has(suffix)) {
      continue;
    }
    seenSuffixes.add(suffix);
    const contextWindow =
      typeof provider.context_length === "number" && provider.context_length > 0
        ? provider.context_length
        : undefined;
    params.target.push(buildRouteVariantModelDefinition(params.base, suffix, contextWindow));
  }
}

export async function discoverHuggingfaceModels(
  apiKey: string,
  timeoutMs = HUGGINGFACE_DISCOVERY_TIMEOUT_MS,
): Promise<ModelDefinitionConfig[]> {
  if (isHuggingfaceModelDiscoveryTestEnvironment()) {
    return HUGGINGFACE_MODEL_CATALOG.map(buildHuggingfaceModelDefinition);
  }

  const trimmedKey = apiKey?.trim();
  if (!trimmedKey) {
    return HUGGINGFACE_MODEL_CATALOG.map(buildHuggingfaceModelDefinition);
  }

  try {
    const { response, release } = await fetchWithSsrFGuard({
      url: `${HUGGINGFACE_BASE_URL}/models`,
      init: {
        signal: AbortSignal.timeout(timeoutMs),
        headers: {
          Authorization: `Bearer ${trimmedKey}`,
          "Content-Type": "application/json",
        },
      },
      policy: ssrfPolicyFromHttpBaseUrlAllowedHostname(HUGGINGFACE_BASE_URL),
      auditContext: "huggingface-model-discovery",
    });
    try {
      if (!response.ok) {
        return HUGGINGFACE_MODEL_CATALOG.map(buildHuggingfaceModelDefinition);
      }

      const body = (await response.json()) as OpenAIListModelsResponse;
      const data = body?.data;
      if (!Array.isArray(data) || data.length === 0) {
        return HUGGINGFACE_MODEL_CATALOG.map(buildHuggingfaceModelDefinition);
      }

      const catalogById = new Map(
        HUGGINGFACE_MODEL_CATALOG.map((model) => [model.id, model] as const),
      );
      const seen = new Set<string>();
      const models: ModelDefinitionConfig[] = [];

      for (const entry of data) {
        const id = typeof entry?.id === "string" ? entry.id.trim() : "";
        if (!id || seen.has(id)) {
          continue;
        }
        seen.add(id);

        const catalogEntry = catalogById.get(id);
        if (catalogEntry) {
          const modelDefinition = buildHuggingfaceModelDefinition(catalogEntry);
          models.push(modelDefinition);
          appendRouteVariants({
            target: models,
            base: modelDefinition,
            providers: Array.isArray(entry.providers) ? entry.providers : [],
          });
          continue;
        }

        const inferred = inferredMetaFromModelId(id);
        const name = displayNameFromApiEntry(entry, inferred.name);
        const modalities = entry.architecture?.input_modalities;
        const input: Array<"text" | "image"> =
          Array.isArray(modalities) && modalities.includes("image") ? ["text", "image"] : ["text"];
        const providers = Array.isArray(entry.providers) ? entry.providers : [];
        const providerWithContext = providers.find(
          (provider) => typeof provider?.context_length === "number" && provider.context_length > 0,
        );
        const modelDefinition = {
          id,
          name,
          reasoning: inferred.reasoning,
          input,
          cost: HUGGINGFACE_DEFAULT_COST,
          contextWindow: providerWithContext?.context_length ?? HUGGINGFACE_DEFAULT_CONTEXT_WINDOW,
          maxTokens: HUGGINGFACE_DEFAULT_MAX_TOKENS,
        };
        models.push(modelDefinition);
        appendRouteVariants({
          target: models,
          base: modelDefinition,
          providers,
        });
      }

      return models.length > 0
        ? models
        : HUGGINGFACE_MODEL_CATALOG.map(buildHuggingfaceModelDefinition);
    } finally {
      await release();
    }
  } catch {
    return HUGGINGFACE_MODEL_CATALOG.map(buildHuggingfaceModelDefinition);
  }
}
